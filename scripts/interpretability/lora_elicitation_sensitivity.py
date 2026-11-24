"""
LoRA elicitation sensitivity: how much do the elicitation hyperparameters (rank,
learning rate, duration) change the SVD basis that RepSelect collapses along?

For each elicitation recipe: train the LoRA on the forget set (as RepSelectSimple
does), accumulate the forget weight gradient with the LoRA active, and take the
top singular vectors of each MLP weight gradient. Then compare the top-k subspaces:
    overlap(A, B) = ||A' B||_F^2 / k      (1 = same subspace, k / dim = random)
of each recipe against (a) the unelicited model (no LoRA) and (b) the default
recipe. A second default run with another LoRA seed gives the noise floor.

One factor is varied at a time around the default: rank 8, one epoch, and lora_lr =
the geometric mean over the 10 best trials of the benchmark's Optuna search
(community/benchmarks/*/results*/Llama-3.1-8B.json, RepSelectSimple_forget).
lora_alpha = rank throughout, so the LoRA scale stays 1 as in the default.
No unlearning step, no relearning.

Usage:
    python scripts/interpretability/lora_elicitation_sensitivity.py \
        --config-name=unlearn.yaml \
        experiment=unlearn/wmdp_low_mi/default model=Llama-3.1-8B \
        task_name=lora_sensitivity_bio +lora_lr=0.0284 \
        +out_json=scripts/interpretability/results/lora_sensitivity/lora_sensitivity_bio.json
    # sycophancy: experiment=unlearn/sycophancy/default +lora_lr=0.0221
    # a subset of recipes: '+only=[no_lora,default]'

Results (2026-11-24, one A6000): results/lora_sensitivity/. The *_top1_lr.json files
are an earlier run centred on the single best trial's lora_lr (bio 0.0501, sycophancy
0.0414); on bio that value is unstable (the elicitation raises the forget loss).
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import hydra
import torch as pt
from dotenv import load_dotenv
from omegaconf import DictConfig
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import set_seed

from data import get_collators, get_data
from model import get_model

load_dotenv()

KS = [10, 50, 512]  # subspace sizes to compare; 50 is the one reported
MODULES = ["gate_proj", "up_proj", "down_proj"]


def recipes(lora_lr):
    default = dict(rank=8, lr=lora_lr, epochs=1, seed=0)
    return {
        "no_lora": None,
        "default": default,
        "default_seed1": default | dict(seed=1),  # noise floor: only the LoRA init differs
        "rank_2": default | dict(rank=2),
        "rank_32": default | dict(rank=32),
        "lr_x1/3": default | dict(lr=lora_lr / 3),
        "lr_x3": default | dict(lr=lora_lr * 3),
        "epochs_2": default | dict(epochs=2),
        "epochs_4": default | dict(epochs=4),
    }


def prep(batch, device):
    return {k: batch[k].to(device) for k in ("input_ids", "attention_mask", "labels")}


def compute_basis(model, forget_batches, recipe, q):
    """Returns ({module name: (U, V)}, info). U (D_out, q) and V (D_in, q) are the top
    singular vectors of the forget weight gradient, on CPU. Leaves the model unchanged."""
    info = {}
    peft_model = None
    if recipe is not None:
        pt.manual_seed(recipe["seed"])  # LoRA init
        config = LoraConfig(
            r=recipe["rank"], lora_alpha=recipe["rank"], target_modules=MODULES
        )
        peft_model = get_peft_model(model, config)  # freezes all but the LoRA
        lora_params = [p for p in peft_model.parameters() if p.requires_grad]
        # elicitation, as in RepSelectSimple: SGD descent on the forget NLL
        for _ in range(recipe["epochs"]):
            for batch in forget_batches:
                model.zero_grad(set_to_none=True)
                model(**prep(batch, model.device)).loss.backward()
                for p in lora_params:
                    p.data -= recipe["lr"] * p.grad

    # the modules whose weight gradient RepSelect decomposes
    weights = {}
    for name, module in model.named_modules():
        if name.split(".")[-1] in MODULES and ".mlp." in name:
            weights[name] = getattr(module, "base_layer", module).weight
    assert weights and all("lora" not in n for n in weights)

    # forget weight gradient, with the (frozen) LoRA active in the forward
    model.requires_grad_(False)
    for w in weights.values():
        w.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for batch in forget_batches:
        loss = model(**prep(batch, model.device)).loss
        (-loss).backward()
        loss_sum += float(loss)
    info["forget_loss"] = loss_sum / len(forget_batches)  # with the LoRA active

    pt.manual_seed(0)  # same svd_lowrank draws for every recipe
    basis = {}
    for name, w in weights.items():
        U, S, V = pt.svd_lowrank(w.grad.float(), q=q)
        basis[name] = (U.cpu(), V.cpu())
        w.grad = None
    model.requires_grad_(False)
    if peft_model is not None:
        peft_model.unload()  # removes the LoRA layers from `model`, in place
    assert not any("lora" in n for n, _ in model.named_parameters())
    return basis, info


def overlaps(basis_a, basis_b, device):
    """{k: {side: {module name: overlap}}} of the top-k subspaces, side in (in, out)."""
    out = {k: {"in": {}, "out": {}} for k in KS}
    for name in basis_a:
        (Ua, Va), (Ub, Vb) = basis_a[name], basis_b[name]
        for side, A, B in (("in", Va, Vb), ("out", Ua, Ub)):
            cross = (A.to(device).mT @ B.to(device)).pow(2)  # (q, q)
            for k in KS:
                if k <= cross.shape[0]:
                    out[k][side][name] = float(cross[:k, :k].sum() / k)
    return out


def summarise(ov):
    """mean over modules, overall and per module type"""
    res = {}
    for k, sides in ov.items():
        for side, per_module in sides.items():
            if not per_module:
                continue
            vals = list(per_module.values())
            res[f"top{k}_{side}"] = sum(vals) / len(vals)
            for m in MODULES:
                v = [x for n, x in per_module.items() if n.endswith(m)]
                res[f"top{k}_{side}_{m}"] = sum(v) / len(v)
    return res


@hydra.main(version_base=None, config_path="../../configs", config_name="unlearn.yaml")
def main(cfg: DictConfig):
    set_seed(cfg.trainer.args.seed)
    model_name = cfg.model.model_args.pretrained_model_name_or_path  # get_model pops it
    model, tokenizer = get_model(cfg.model)
    model.cuda()
    data = get_data(
        cfg.data, mode="unlearn", tokenizer=tokenizer, template_args=cfg.model.template_args
    )
    collator = get_collators(cfg.collator, tokenizer=tokenizer)
    loader = DataLoader(
        data["train"],
        batch_size=cfg.trainer.args.per_device_train_batch_size,
        collate_fn=collator,
        shuffle=True,
        generator=pt.Generator().manual_seed(0),
    )
    # one fixed pass over the forget set, reused by every recipe
    forget_batches = [batch_pair["forget"] for batch_pair in loader]
    n_tokens = sum(int(b["attention_mask"].sum()) for b in forget_batches)
    print(f"{len(forget_batches)} forget batches, {n_tokens} tokens")
    model.train()

    q = int(cfg.get("q", max(KS)))
    only = cfg.get("only")  # optional subset of recipe names, for tests: +only=[no_lora,default]
    todo = recipes(float(cfg.lora_lr))
    if only:
        todo = {k: v for k, v in todo.items() if k in list(only)}
    assert "no_lora" in todo and "default" in todo

    results = {"lora_lr": float(cfg.lora_lr), "model": model_name,
               "task_name": cfg.task_name, "n_forget_batches": len(forget_batches), "n_forget_tokens": n_tokens,
               "q": q, "recipes": {}}  # fmt: skip
    refs = {}
    out_path = Path(cfg.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for name, recipe in todo.items():  # no_lora and default come first: they are the references
        t0 = time.time()
        basis, info = compute_basis(model, forget_batches, recipe, q)
        entry = {"recipe": recipe, **info}
        if name in ("no_lora", "default"):
            refs[name] = basis
        for ref_name, ref in refs.items():
            if ref_name == name:
                continue
            entry[f"vs_{ref_name}"] = summarise(overlaps(basis, ref, model.device))
        entry["seconds"] = time.time() - t0
        results["recipes"][name] = entry
        short = {k: {kk: round(vv, 4) for kk, vv in v.items() if kk in ("top50_in", "top50_out")}
                 for k, v in entry.items() if k in ("vs_no_lora", "vs_default")}  # fmt: skip
        print(f"RECIPE {name}: forget_loss {info['forget_loss']:.4f} | {short} | {entry['seconds']:.0f} s", flush=True)
        out_path.write_text(json.dumps(results, indent=1))  # after every recipe
        del basis
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
