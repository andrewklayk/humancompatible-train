# general
from math import prod
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.functional import binary_cross_entropy as bce
# fairness
from humancompatible.train.fairness.constraints import demographic_parity, equalized_odds
from humancompatible.train.fairness.utils import BalancedBatchSampler, ProportionalBatchSampler
# experiment
from model import FairnessClassifier
from data import load_income
# hydra
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    # data
    (f_tr, g_tr, y_tr, f_val, g_val, y_val, f_test, g_test, y_test) = load_income(
        cfg.data.states, cfg.data.sens_attrs, val_split=True, split_seed=cfg.split_seed
    )
    datasets = { "train": TensorDataset(torch.tensor(f_tr), torch.tensor(g_tr), torch.tensor(y_tr)),
        "val": TensorDataset(torch.tensor(f_val), torch.tensor(g_val), torch.tensor(y_val)),
        "test": TensorDataset(torch.tensor(f_test), torch.tensor(g_test), torch.tensor(y_test)) }

    if cfg.data.sampling == "balanced":
        dataloader = DataLoader(
            datasets["train"],
            batch_sampler=BalancedBatchSampler(datasets["train"].tensors[1], batch_size=cfg.data.batch_size),
        )
    elif cfg.data.sampling == "proportional":
        dataloader = DataLoader(
            datasets["train"],
            batch_sampler=ProportionalBatchSampler(datasets["train"].tensors[1], batch_size=cfg.data.batch_size),
        )
    elif cfg.data.sampling is None:
        dataloader = DataLoader(datasets["train"], batch_size=cfg.data.batch_size, shuffle=True)
    else:
        raise ValueError(f"Unknown sampling option: {cfg.data.sampling}")

    # one constraint block per sensitive attribute, each with its own bound
    sizes = cfg.data.get("group_sizes", [g_tr.shape[1]])
    assert prod(sizes) == g_tr.shape[1], (sizes, g_tr.shape)
    bounds = list(cfg.bound) if OmegaConf.is_list(cfg.bound) else [cfg.bound] * len(sizes)
    c_bound = torch.cat([torch.full((k,), b) for k, b in zip(sizes, bounds)])

    def fairness(pred, sens):
        # groups are crossed one-hots in itertools.product order; sum out the other attributes
        s = sens.reshape(-1, *sizes)
        return torch.cat([
            demographic_parity(pred, s.movedim(i + 1, -1).reshape(len(sens), -1, k).sum(1),
                               mode="overall", absolute=False, ratio=True)
            for i, k in enumerate(sizes)
        ])

    # model
    torch.manual_seed(cfg.torch_seed)
    model = FairnessClassifier(
        fairness_constraint=fairness,
        input_dim=f_tr.shape[1],
        hidden_dim=32,
        output_dim=1
    )

    # dual optimizer
    dual_opt = instantiate(cfg.method.dual, m = len(c_bound))

    #### run ####
    history_df = train(
        model,
        dataloader,
        datasets,
        primal=torch.optim.Adam(model.parameters(), lr=cfg.method.primal_lr),
        dual=dual_opt,
        epochs=cfg.epochs,
        c_bound=c_bound
    )

    # one column per config value (e.g. method.dual.lr), repeated on every epoch row
    history_df = history_df.merge(pd.json_normalize(OmegaConf.to_container(cfg, resolve=True)), how="cross")
    history_df.to_csv(Path(HydraConfig.get().runtime.output_dir) / "history.csv", index=False)

    

def eval_model(model, dataset):
    features, groups, labels = dataset[:]
    preds, constraint = model(features, sens=groups)
    loss = bce(preds, labels)
    return loss, constraint

def full_eval_dict(model, datasets, epoch, c_bound):
    with torch.no_grad():
        train_loss, train_constraint = eval_model(model, datasets["train"])
        val_loss, val_constraint = eval_model(model, datasets["val"])
        test_loss, test_constraint = eval_model(model, datasets["test"])

    res_dict = {}
    res_dict.update({f"train_c{j}": train_constraint[j].item() for j in range(len(train_constraint))})
    res_dict.update({f"val_c{j}": val_constraint[j].item() for j in range(len(val_constraint))})
    res_dict.update({f"test_c{j}": test_constraint[j].item() for j in range(len(test_constraint))})
    res_dict.update({
        "epoch": epoch,
        "train_loss": train_loss.item(),
        "val_loss": val_loss.item(),
        "test_loss": test_loss.item(),
        # bounds differ per constraint, so log the violation here
        **{f"{s}_viol": (c - c_bound).max().item() for s, c in
           [("train", train_constraint), ("val", val_constraint), ("test", test_constraint)]},
    })
    return res_dict

def train(model, loader: torch.utils.data.DataLoader, datasets, primal, dual, epochs, c_bound) -> pd.DataFrame:
    # TODO: add group reweighing in loss for BalancedBatchSampler ; (almost) not needed for Proportional...
    model.train()
    history = []

    # evaluate on validation set
    model.eval()
    res_dict = full_eval_dict(model, datasets, 0, c_bound)
    history.append(res_dict)
    model.train()

    for epoch in range(1, epochs+1):
        for batch in loader:
            primal.zero_grad()

            features, groups, labels = batch
            preds, constraint = model(features, sens=groups)
            constraint -= c_bound
            
            loss = bce(preds, labels)
            lagr = dual.forward_update(loss, constraint)
            
            lagr.backward()
            primal.step()

        # evaluate on validation set
        model.eval()
        res_dict = full_eval_dict(model, datasets, epoch, c_bound)
        history.append(res_dict)
        model.train()

    return pd.DataFrame(history)


if __name__ == "__main__":
    main()
