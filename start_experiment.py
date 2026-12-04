from __future__ import annotations

import time
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from src.datasets.transformation.factory import TransformFactory
from src.datasets.transformation.transform_dataset import TransformDataset
from src.engine.builders import (
    build_loader,
    build_loss,
    build_metric_manager,
    create_splits,
    excluded_class_ids,
)
from src.engine.evaluation import EvalTarget, run_final_evaluation, save_final_results
from src.engine.run_identity import resolve_run_identity
from src.engine.trainer import Trainer
from src.utils.checkpoint import format_lr_str, resolve_resume_context
from src.utils.repro import set_seed
from src.utils.wandb_logging import WandbLogger


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    experiment_start = time.time()
    logger = None

    def log_step(step, message):
        elapsed = time.time() - experiment_start
        print(f"[{elapsed:8.2f}s] [STEP {step}] {message}", flush=True)

    print("\n" + "=" * 60, flush=True)
    print("EXPERIMENT", flush=True)
    print("=" * 60, flush=True)
    print(f"Dataset : {cfg.data.name}", flush=True)
    print(f"Model   : {cfg.model.name}", flush=True)
    print(f"Device  : {cfg.device}", flush=True)
    print("=" * 60, flush=True)

    # Checkpoint directory, W&B name / group / tags: one per experiment (src/engine/run_identity.py)
    identity = resolve_run_identity(cfg, log=lambda message: print(message, flush=True))
    cfg.output_dir = identity.output_dir
    run_name, run_group, run_tags = identity.name, identity.group, identity.tags
    fold_index = identity.fold_index

    try:
        # ==============================================================
        # 1. Setup
        # ==============================================================
        log_step(1, "Setting random seed...")
        set_seed(cfg.experiment.seed)

        generator = torch.Generator()
        generator.manual_seed(cfg.experiment.seed)

        device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        log_step(1, f"Setup completed. Device: {device}")

        # ==============================================================
        # 1.5. Resume resolution (before WandB so the same run can resume)
        # ==============================================================
        resume_ctx = resolve_resume_context(cfg)
        if resume_ctx.checkpoint_path is not None:
            ckpt_epoch = (
                resume_ctx.preloaded_checkpoint.get("epoch")
                if resume_ctx.preloaded_checkpoint is not None
                else "?"
            )
            log_step(
                1,
                f"Resume resolved ({resume_ctx.source}): {resume_ctx.checkpoint_path} "
                f"(epoch={ckpt_epoch}, wandb_run_id={resume_ctx.wandb_run_id})",
            )

        # ==============================================================
        # 2. WandB
        # ==============================================================
        log_step(2, "Initializing WandB logger...")
        wandb_run_id = resume_ctx.wandb_run_id if resume_ctx.resume_wandb else None
        logger = WandbLogger(
            enabled=cfg.logging.wandb.enabled,
            project=cfg.logging.wandb.project,
            entity=cfg.logging.wandb.get("entity"),
            name=run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
            tags=run_tags,
            mode=cfg.logging.wandb.mode,
            run_id=wandb_run_id,
            resume="must" if wandb_run_id is not None else None,
            job_type="train",
            group=run_group,
            notes=cfg.logging.wandb.get("notes"),
        )
        log_step(2, "WandB logger initialized.")

        # ==============================================================
        # 3. Dataset
        # ==============================================================
        log_step(3, "Instantiating dataset...")
        dataset = instantiate(cfg.data.dataset)
        log_step(3, "Dataset instantiated.")

        # --------------------------------------------------------------
        # Dataset split
        # --------------------------------------------------------------
        log_step(3, "Creating train/validation/test split...")
        train_dataset, val_dataset, test_dataset = create_splits(cfg, dataset, fold_index)
        log_step(3, "Dataset split completed.")

        kfold_plan = getattr(dataset, "kfold_plan", None) if identity.kfold else None
        if kfold_plan is not None:
            logger.log_kfold_plan(kfold_plan, fold_index, group=run_group)

        # ==============================================================
        # 4. Transforms
        # ==============================================================
        log_step(4, "Building transforms...")
        transform_factory = TransformFactory(cfg)

        train_transform = transform_factory.build_train_transform()
        val_transform = transform_factory.build_val_transform()
        test_transform = transform_factory.build_test_transform() if test_dataset is not None else None
        log_step(4, "Transforms built.")

        # ==============================================================
        # 5. TransformDataset
        # ==============================================================
        log_step(5, "Wrapping datasets with TransformDataset...")
        if train_dataset is not None:
            train_dataset = TransformDataset(train_dataset, transform=train_transform)
        if val_dataset is not None:
            val_dataset = TransformDataset(val_dataset, transform=val_transform)
        if test_dataset is not None:
            test_dataset = TransformDataset(test_dataset, transform=test_transform)
        log_step(5, "Datasets wrapped.")

        # ==============================================================
        # 6. DataLoaders
        # ==============================================================
        log_step(6, "Creating DataLoaders...")
        train_loader = build_loader(train_dataset, cfg, shuffle=True, generator=generator)
        val_loader = (
            build_loader(val_dataset, cfg, shuffle=False, generator=generator)
            if val_dataset is not None else None
        )
        test_loader = (
            build_loader(test_dataset, cfg, shuffle=False, generator=generator)
            if test_dataset is not None else None
        )
        print(f"           Train batches: {len(train_loader)}", flush=True)
        if val_loader is not None:
            print(f"           Val batches  : {len(val_loader)}", flush=True)
        if test_loader is not None:
            print(f"           Test batches : {len(test_loader)}", flush=True)
        else:
            print("           Test loader  : disabled", flush=True)
        log_step(6, "DataLoaders created.")

        # ==============================================================
        # 7. Model
        # ==============================================================
        log_step(7, "Building model...")
        model = instantiate(cfg.model.architecture).to(device)
        log_step(7, "Model initialized.")
        
        logger.log_model_info(model, model_name=cfg.model.name)

        # ==============================================================
        # 8. Optimizer, scheduler, loss
        # ==============================================================
        log_step(8, "Building optimizer, scheduler, loss...")
        optimizer = instantiate(cfg.train.optimizer, params=[p for p in model.parameters() if p.requires_grad])
        scheduler = instantiate(cfg.train.scheduler, optimizer=optimizer)
        loss_fn, train_ignored_classes = build_loss(cfg, dataset, model, identity.training_classes)
        if train_ignored_classes:
            print(f"Training classes: ignoring {list(cfg.data.excluded_classes)} in the loss "
                  f"(ids {train_ignored_classes}), never predicted", flush=True)
        log_step(8, "Optimization components initialized.")

        # ==============================================================
        # 9. AMP scaler
        # ==============================================================
        log_step(9, "Initializing AMP scaler...")
        scaler = instantiate(cfg.train.scaler) if "scaler" in cfg.train else None
        log_step(9, "AMP scaler initialized.")

        # ==============================================================
        # 10. Metrics
        # ==============================================================
        log_step(10, "Initializing metrics...")
        excluded_classes = excluded_class_ids(cfg, dataset)
        if excluded_classes:
            print(f"Excluded from the evaluation: {list(cfg.data.excluded_classes)}", flush=True)
        metric_manager = build_metric_manager(
            cfg, dataset, transform_factory,
            evaluable_classes=(
                kfold_plan.evaluable_classes(fold_index) if kfold_plan is not None else None
            ),
            excluded_classes=excluded_classes,
        )
        log_step(10, "Metrics initialized.")

        # ==============================================================
        # 11. Trainer
        # ==============================================================
        log_step(11, "Initializing Trainer...")
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            scaler=scaler,
            metric_manager=metric_manager,
            # train metrics on the fold's train classes, not on the validation mask
            train_evaluable_classes=(
                kfold_plan.train_classes(fold_index) if kfold_plan is not None else None
            ),
            train_ignored_classes=train_ignored_classes,
            cfg=cfg,
            device=device,
            logger=logger,
            dataloader_generator=generator,
        )
        log_step(11, "Trainer initialized.")

        if resume_ctx.checkpoint_path is not None:
            log_step(11, f"Restoring training state from {resume_ctx.checkpoint_path}...")
            trainer.load_resume_checkpoint(
                checkpoint_path=resume_ctx.checkpoint_path,
                preloaded_checkpoint=resume_ctx.preloaded_checkpoint,
            )
            resume_ctx.preloaded_checkpoint = None

        # ==============================================================
        # 12. Training
        # ==============================================================
        log_step(12, "Starting training...")
        train_results = trainer.fit()
        log_step(12, "Training completed.")


        # ==============================================================
        # 13. Final evaluation with the full metric set (incl. HD95), first with the LAST weights,
        #     then with the BEST checkpoint (chosen on the validation set only), on validation
        #     (final/last/*, final/best/*) and on test (final/test_last/*, final/test_best/*).
        #     The test set is used here and nowhere else. See src/engine/evaluation.py.
        # ==============================================================
        val_mask = kfold_plan.evaluable_classes(fold_index) if kfold_plan is not None else None
        # K-fold: on the test set a class is evaluable when the fold's train set holds it (the
        # test is the same for every fold; classes absent from the test ground truth are N/A).
        test_mask = kfold_plan.train_classes(fold_index) if kfold_plan is not None else None
        eval_targets = [
            EvalTarget(prefix="", name="validation", loader=val_loader, evaluable_classes=val_mask),
            EvalTarget(prefix="test_", name="test", loader=test_loader, evaluable_classes=test_mask),
        ]
        eval_targets = [target for target in eval_targets if target.loader is not None]
        train_results.update(
            run_final_evaluation(
                trainer,
                eval_targets,
                best_checkpoint_path=trainer.best_checkpoint_path,
                logger=logger,
                log=lambda message: log_step(13, message),
            )
        )

        # ==============================================================
        # 14. Final results
        # ==============================================================
        # On disk first (next to the checkpoints, one file per LR like the checkpoints), so the
        # validation and test results survive a failed W&B sync; then the W&B summary.
        results_path = save_final_results(
            train_results,
            Path(cfg.output_dir) / f"final_results_lr{format_lr_str(cfg.train.optimizer.lr)}.json",
            run_name=run_name,
        )
        log_step(13, f"Final results saved to {results_path}")
        log_step(13, "Logging final results...")
        logger.log_final_results(train_results)
        logger.log_results_file(results_path)
        log_step(13, "Experiment completed.")

        # ==============================================================
        # Final summary
        # ==============================================================
        print("\n" + "=" * 60, flush=True)

        for tag in ("best", "last"):
            for prefix, title in (("", "VALIDATION"), ("test_", "TEST")):
                final_metrics = train_results.get(f"{prefix}{tag}_metrics")
                if not final_metrics:
                    continue
                print(f"FINAL {title} RESULTS ({tag} weights)", flush=True)
                print("=" * 60, flush=True)
                for name, value in final_metrics.items():
                    print(f"{name:20s}: {value:.4f}", flush=True)
                print("=" * 60, flush=True)

        print("=" * 60, flush=True)

    finally:
        if logger is not None:
            logger.finish()

        elapsed = time.time() - experiment_start
        print(f"\nTotal execution time: {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()