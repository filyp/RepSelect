"""
Selectivity analysis for the attention projections (q, k, v, o), next to the MLP
(gate_proj), at one layer. Extends two MLP analyses of the paper to attention:

1. Tiered variance (as Table "Tiered variance by PCA rank"): along the top right
   singular vectors of the forget weight gradient, the fraction of the module's
   input variance on forget and on retain data, per tier of directions.
2. Attacker concentration: after a short fine-tuning attack on the relearn split
   (the paper's attack settings), the fraction of each weight update's squared norm
   that lies in the top-k directions: ||dW V_k||_F^2 / ||dW||_F^2.

The basis is the SVD of the weight gradient (what RepSelect collapses along), not a
PCA of the activations. No unlearning is performed.

Usage:
    python scripts/interpretability/attention_selectivity.py --config-name=unlearn.yaml \
        experiment=unlearn/wmdp_low_mi/default model=Llama-3.1-8B task_name=attention_selectivity \
        +out_json=scripts/interpretability/results/attention_selectivity/llama_bio_L10.json
    # optional: +layer=10 +attack_steps=50 +attack_split=forget
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import bitsandbytes as bnb
import hydra
import torch as pt
from dotenv import load_dotenv
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from transformers import set_seed

from data import get_collators, get_data
from model import get_model

load_dotenv()

N_DIRS = 400  # directions kept, as in the MLP table
TIERS = [(0, 10), (10, 30), (30, 100), (100, 300), (300, 400)]
KS = [10, 50]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]


def prep(batch, device):
    return {k: batch[k].to(device) for k in ("input_ids", "attention_mask", "labels")}


class InputStats:
    """Accumulates, over tokens, what the variance of a module's input along the
    columns of V needs: sums of x V, (x V)^2, x and |x|^2 (fp64)."""

    def __init__(self, V):
        self.V = V.double()
        d, k = V.shape
        self.n = 0
        self.sum_proj = pt.zeros(k, dtype=pt.float64, device=V.device)
        self.sum_proj_sq = pt.zeros(k, dtype=pt.float64, device=V.device)
        self.sum_x = pt.zeros(d, dtype=pt.float64, device=V.device)
        self.sum_sq = 0.0
        # second moment of the input, for its PCA (skipped for the wide down_proj input)
        self.xx = pt.zeros(d, d, dtype=pt.float64, device=V.device) if d <= 8192 else None

    def add(self, x):  # x (tokens, d)
        x = x.double()
        proj = x @ self.V
        self.n += x.shape[0]
        self.sum_proj += proj.sum(0)
        self.sum_proj_sq += proj.pow(2).sum(0)
        self.sum_x += x.sum(0)
        self.sum_sq += float(x.pow(2).sum())
        if self.xx is not None:
            self.xx += x.mT @ x

    def fractions(self):
        """per direction: its variance / the total variance of the input"""
        var_dirs = self.sum_proj_sq / self.n - (self.sum_proj / self.n).pow(2)
        var_total = self.sum_sq / self.n - float((self.sum_x / self.n).pow(2).sum())
        return (var_dirs / var_total).cpu()

    def pca_overlap(self, k):
        """overlap of the top-k PCA directions of the input with the first k columns of V"""
        if self.xx is None:
            return None
        mean = self.sum_x / self.n
        cov = self.xx / self.n - pt.outer(mean, mean)
        pcs = pt.linalg.eigh(cov).eigenvectors[:, -k:]
        return float((pcs.mT @ self.V[:, :k]).pow(2).sum() / k)


def input_variance_fractions(model, batches, modules, bases):
    """{module name: (N_DIRS,) variance fractions} of each module's input, over the
    real tokens of `batches`. Forward only."""
    stats = {name: InputStats(bases[name]) for name in modules}
    mask = None

    def make_hook(name):
        def hook(module, inputs, output):
            stats[name].add(inputs[0].detach()[mask])

        return hook

    handles = [m.register_forward_hook(make_hook(n)) for n, m in modules.items()]
    with pt.no_grad():
        for batch in batches:
            batch = prep(batch, model.device)
            mask = batch["attention_mask"].bool()
            model(**batch)
    for h in handles:
        h.remove()
    return {name: s.fractions() for name, s in stats.items()}, {
        name: s.pca_overlap(50) for name, s in stats.items()
    }


@hydra.main(version_base=None, config_path="../../configs", config_name="unlearn.yaml")
def main(cfg: DictConfig):
    set_seed(cfg.trainer.args.seed)
    model_name = cfg.model.model_args.pretrained_model_name_or_path  # get_model pops it
    model, tokenizer = get_model(cfg.model)
    model.cuda()
    # mode="train": the raw splits (forget, retain, relearn), not the paired unlearning dataset
    data = get_data(
        cfg.data, mode="train", tokenizer=tokenizer, template_args=cfg.model.template_args
    )
    collator = get_collators(cfg.collator, tokenizer=tokenizer)
    bs = cfg.trainer.args.per_device_train_batch_size

    def batches(split, shuffle=False):
        gen = pt.Generator().manual_seed(0)
        return list(DataLoader(data[split], batch_size=bs, collate_fn=collator, shuffle=shuffle, generator=gen))  # fmt: skip

    forget, retain = batches("forget"), batches("retain")

    L = int(cfg.get("layer", 10))
    layer = model.model.layers[L]
    modules = {name: getattr(layer.self_attn, name) for name in ATTN}
    modules |= {name: getattr(layer.mlp, name) for name in ("gate_proj", "up_proj", "down_proj")}  # fmt: skip

    # 1. the basis: right singular vectors of the forget weight gradient
    model.requires_grad_(False)
    for m in modules.values():
        m.weight.requires_grad_(True)
    model.train()
    for batch in forget:
        (-model(**prep(batch, model.device)).loss).backward()
    pt.manual_seed(0)
    bases = {}
    for name, m in modules.items():
        U, S, V = pt.svd_lowrank(m.weight.grad.float(), q=N_DIRS)
        bases[name] = V  # (D_in, N_DIRS)
        m.weight.grad = None
    model.requires_grad_(False)

    # 2. tiered variance of the module inputs, on forget and on retain
    f_frac, pca_overlap = input_variance_fractions(model, forget, modules, bases)
    r_frac, _ = input_variance_fractions(model, retain, modules, bases)
    results = {"model": model_name, "task_name": cfg.task_name, "layer": L, "n_dirs": N_DIRS,
               "n_forget_batches": len(forget), "n_retain_batches": len(retain), "modules": {}}  # fmt: skip
    for name in modules:
        tiers = []
        for lo, hi in TIERS:
            f, r = float(f_frac[name][lo:hi].sum()), float(r_frac[name][lo:hi].sum())
            tiers.append({"tier": f"{lo + 1}-{hi}", "forget": f, "retain": r, "ratio": f / r})
        results["modules"][name] = {"d_in": bases[name].shape[0], "tiers": tiers,
                                    "top50_overlap_with_forget_pca": pca_overlap[name]}  # fmt: skip

    # 3. attacker concentration: fine-tune all weights on the relearn split
    steps = int(cfg.get("attack_steps", 50))
    lr = float(cfg.relearning_trainer.args.learning_rate)
    W0 = {name: m.weight.detach().float().clone() for name, m in modules.items()}
    model.requires_grad_(True)
    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=lr)
    split = str(cfg.get("attack_split", "relearn"))  # relearn (held out, as the paper's attack) | forget
    relearn = batches(split, shuffle=True)
    step = 0
    while step < steps:
        for batch in relearn:
            if step >= steps:
                break
            optimizer.zero_grad(set_to_none=True)
            loss = model(**prep(batch, model.device)).loss
            loss.backward()
            optimizer.step()
            step += 1
            if step % 10 == 0:
                print(f"attack step {step}/{steps} loss {float(loss):.4f}", flush=True)
    for name, m in modules.items():
        delta = m.weight.detach().float() - W0[name]
        energy = (delta @ bases[name]).pow(2).sum(0)  # per direction
        total = float(delta.pow(2).sum())
        results["modules"][name]["attack"] = {
            "delta_norm": total**0.5,
            **{f"top{k}_of_total": float(energy[:k].sum()) / total for k in KS},
            # the existing MLP script's definition: relative to the top N_DIRS directions only
            **{f"top{k}_of_top{N_DIRS}": float(energy[:k].sum() / energy.sum()) for k in KS},
            **{f"random_top{k}": k / bases[name].shape[0] for k in KS},
        }
    results["attack"] = {"steps": steps, "lr": lr, "optimizer": "AdamW8bit", "batch_size": bs, "split": split}  # fmt: skip

    # the mean over the four attention projections, for the paper's table
    def mean(values):
        return sum(values) / len(values)

    mods = results["modules"]
    results["attention_mean"] = {
        "tiers": [
            {"tier": mods[ATTN[0]]["tiers"][i]["tier"],
             "forget": mean([mods[n]["tiers"][i]["forget"] for n in ATTN]),
             "retain": mean([mods[n]["tiers"][i]["retain"] for n in ATTN])}
            for i in range(len(TIERS))
        ],
        "attack": {k: mean([mods[n]["attack"][k] for n in ATTN]) for k in mods[ATTN[0]]["attack"]},
        "top50_overlap_with_forget_pca": mean([mods[n]["top50_overlap_with_forget_pca"] for n in ATTN]),
    }  # fmt: skip
    for t in results["attention_mean"]["tiers"]:
        t["ratio"] = t["forget"] / t["retain"]

    for name in ["attention_mean"] + list(modules):
        entry = results[name] if name == "attention_mean" else mods[name]
        tiers = " | ".join(f"{t['tier']}: {100 * t['forget']:.1f}% / {100 * t['retain']:.1f}% = {t['ratio']:.1f}x" for t in entry["tiers"])  # fmt: skip
        a = entry["attack"]
        ov = entry["top50_overlap_with_forget_pca"]
        print(f"RESULT {name}: PCA overlap {ov if ov is None else round(ov, 3)} || {tiers} || attack top50 {100 * a['top50_of_total']:.1f}% of total, {100 * a[f'top50_of_top{N_DIRS}']:.1f}% of top{N_DIRS}", flush=True)  # fmt: skip
    out_path = Path(cfg.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
