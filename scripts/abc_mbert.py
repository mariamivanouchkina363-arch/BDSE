"""E-A of PREREGISTRATION_abc.md: scripts/gate4_mbert.py (gate 4, unchanged there) plus two atom-token readouts.

    python scripts/abc_mbert.py --task qm9_alpha@boom --readout atomsumbnlin --seed 0 --out-dir runs_abc/ea/...

atomsum / atomsumbnlin = sum / sumbnlin restricted to atom tokens: element symbols (B Br C Cl F I N O P S b c n o p s)
and bracket atoms ([nH], [C@@H], [N+], ...). [CLS], [SEP], [PAD], branch and ring-closure digits, bond symbols and the
other non-atom tokens are left out of the sum; they still enter the transformer as context. The mean and sumbnlin paths
are copied from gate4_mbert.py without change.

Readouts: mean = BOOM (masked mean over tokens -> ModernBertPredictionHead -> dropout -> linear); sum = masked sum over
the same tokens -> the same head; sumbnlin = masked sum -> BatchNorm1d -> the same final linear layer (head bypassed).
Everything else follows BOOM experiments/ModernBERT (model.py, tokenizer.py and vocab_smi.txt imported unchanged from
third_party/mode): regex SMILES tokenizer, padding to 256 tokens; ModernBertConfig with 8 layers, 12 heads of 64,
intermediate 1152, vocabulary 1123; labels standardised with the training mean and standard deviation; HF Trainer with
10 epochs, batch 32, lr 1e-5, warmup ratio 0.1, cosine schedule down to 1e-6, gradient clipping 1, no evaluation during
training; the final model is used.
Deviations, the same for every readout: training uses our train split (BOOM's train minus the 10% validation part);
the last incomplete batch of an epoch is dropped (batch norm needs >1 sample); the seed is the run's seed (BOOM: 42).
Writes val/id/ood predictions (columns smiles,y) and run.json to --out-dir; it prints no OOD metric.
"""
import argparse
import importlib.util
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
BOOM = osp.join(ROOT, "third_party", "mode", "ModernBERT")


def load(name):
    spec = importlib.util.spec_from_file_location(f"boom_modernbert_{name}", osp.join(BOOM, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ATOM_PLAIN = {"B", "Br", "C", "Cl", "F", "I", "N", "O", "P", "S", "b", "c", "n", "o", "p", "s"}
SPECIAL = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"}


def atom_token_table(tok):
    """Boolean lookup over the vocabulary: True for tokens that denote one atom."""
    table = torch.zeros(len(tok.vocab), dtype=torch.bool)
    for t, i in tok.vocab.items():
        table[i] = t in ATOM_PLAIN or (t.startswith("[") and t.endswith("]") and t not in SPECIAL)
    return table


def make_model(readout, atom_table=None):
    from transformers.modeling_outputs import SequenceClassifierOutput
    from transformers.models.modernbert import ModernBertConfig
    mb = load("model")

    class Readout(mb.ModernBertAdapted):
        def __init__(self, config):
            super().__init__(config)
            if readout in ("sumbnlin", "atomsumbnlin"):
                del self.head
                self.bn = torch.nn.BatchNorm1d(config.hidden_size)
            if readout.startswith("atom"):
                self.register_buffer("atom_table", atom_table.clone(), persistent=False)

        def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            self._maybe_set_compile()
            h = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)[0]
            if readout.startswith("atom"):
                s = (h * (attention_mask * self.atom_table[input_ids]).unsqueeze(-1)).sum(dim=1)
            else:
                s = (h * attention_mask.unsqueeze(-1)).sum(dim=1)
            if readout == "mean":  # BOOM's pooling, written as in model.py
                logits = self.classifier(self.drop(self.head(s / attention_mask.sum(dim=1, keepdim=True))))
            elif readout in ("sum", "atomsum"):
                logits = self.classifier(self.drop(self.head(s)))
            else:
                logits = self.classifier(self.bn(s))
            loss = None if labels is None else torch.nn.functional.mse_loss(logits.squeeze(), labels.squeeze())
            return SequenceClassifierOutput(loss=loss, logits=logits)

    heads, head_size = 12, 64
    hidden = heads * head_size
    config = ModernBertConfig(num_labels=1, problem_type="regression", classifier_pooling="mean", reference_compile=False,
                              num_hidden_layers=8, num_attention_heads=heads, hidden_size=hidden,
                              intermediate_size=int(hidden * 1.5), vocab_size=1123, pad_token_id=0, eos_token_id=8,
                              bos_token_id=7, cls_token_id=2, sep_token_id=3)
    return Readout(config)


class Tokenized(torch.utils.data.Dataset):
    def __init__(self, tok, smiles, y):
        enc = tok(list(smiles), padding="max_length", truncation=True, max_length=256)
        self.ids = torch.tensor(enc["input_ids"])
        self.mask = torch.tensor(enc["attention_mask"])
        self.y = torch.tensor(np.asarray(y, np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return dict(input_ids=self.ids[i], attention_mask=self.mask[i], labels=self.y[i])


@torch.no_grad()
def predict(model, ds, dev, batch_size=256):
    model.eval()
    out = []
    for b in torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False):
        out.append(model(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev)).logits.float().cpu())
    pred = torch.cat(out).numpy().reshape(-1)
    assert len(pred) == len(ds)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--readout", required=True, choices=["mean", "sum", "sumbnlin", "atomsum", "atomsumbnlin"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--max-mols", type=int, default=None, help="smoke tests only")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    assert torch.cuda.device_count() <= 1, "one GPU per run (the HF Trainer would otherwise split the batch)"
    from transformers import Trainer, TrainingArguments, set_seed
    import transformers

    df = pd.read_csv(osp.join(ROOT, "data", "splits", f"{a.task}.csv"))
    if a.max_mols:
        df = pd.concat([g.sample(min(len(g), a.max_mols // 4), random_state=0) for _, g in df.groupby("split")])
    tr = df[df.split == "train"]
    mu, sd = tr.y.mean(), tr.y.std(ddof=0)  # numpy std, as in BOOM's dataset.py
    tok = load("tokenizer").SMILESTokenizer(vocab_file=osp.join(BOOM, "vocab_smi.txt"))
    sets = {s: Tokenized(tok, df[df.split == s].smiles, (df[df.split == s].y - mu) / sd) for s in ("train", "val", "id", "ood")}

    set_seed(a.seed)
    model = make_model(a.readout, atom_token_table(tok))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{a.task} {a.readout} seed {a.seed}: {len(sets['train'])} train molecules, {n_params / 1e6:.2f}M parameters", flush=True)
    lr = 1e-5
    args = TrainingArguments(output_dir=a.out_dir, eval_strategy="no", do_train=True, per_device_train_batch_size=32,
                             per_device_eval_batch_size=256, num_train_epochs=a.epochs, max_grad_norm=1, learning_rate=lr,
                             warmup_ratio=0.1, logging_strategy="steps", logging_steps=1000, save_strategy="no",
                             report_to="none", lr_scheduler_type="cosine_with_min_lr", lr_scheduler_kwargs={"min_lr": lr * 0.1},
                             seed=a.seed, dataloader_drop_last=True, disable_tqdm=True)
    t0 = time.time()
    trainer = Trainer(model=model, args=args, train_dataset=sets["train"])
    trainer.train()
    preds = {}
    for s in ("val", "id", "ood"):  # own loop: dataloader_drop_last would also drop the last batch of a prediction set
        preds[s] = predict(trainer.model, sets[s], trainer.args.device) * sd + mu
        pd.DataFrame({"smiles": df[df.split == s].smiles, "y": preds[s]}).to_csv(osp.join(a.out_dir, f"{s}_preds.csv"), index=False)
    val_rmse = float(np.sqrt(np.mean((preds["val"] - df[df.split == "val"].y.to_numpy()) ** 2)))
    json.dump(dict(task=a.task, readout=a.readout, seed=a.seed, n_params=n_params, val_rmse=val_rmse, seconds=time.time() - t0,
                   torch=torch.__version__, transformers=transformers.__version__), open(osp.join(a.out_dir, "run.json"), "w"), indent=1)
    print(f"finished: val RMSE {val_rmse:.4g}", flush=True)


if __name__ == "__main__":
    main()
