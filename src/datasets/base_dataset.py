from abc import ABC, abstractmethod



class BaseSegmentationDataset(ABC):
    CLASS_NAMES: list[str] = []

    def __init__(self, root):
        self.root = root

    @abstractmethod
    def __len__(self):
        """Return the number of samples."""
        raise NotImplementedError

    @abstractmethod
    def _load_sample(self, index):
        raise NotImplementedError

    def __getitem__(self, index):
        # raw sample: transforms are applied by TransformDataset only
        return self._load_sample(index)

    def groups_of(self, indices, group_key: str) -> list:
        """Sorted unique groups (videos / surgeries) of the samples at ``indices``."""
        return sorted({self.samples[index][group_key] for index in indices})

    def log_split(self, train_groups: list, val_groups: list, test_groups: list, group_key: str) -> None:
        """Print split groups and number of samples per split."""
        
        def get_sample_count(groups):
            groups = set(groups)
            return sum(1 for sample in self.samples if sample[group_key] in groups)

        train_count = get_sample_count(train_groups)
        val_count = get_sample_count(val_groups)
        test_count = get_sample_count(test_groups)

        print("\n" + "=" * 60)
        print("DATASET SPLIT")
        print("=" * 60)

        print("\nTrain:")
        print(f"  Groups : {sorted(train_groups)}")
        print(f"  Frames : {train_count}")

        print("\nValidation:")
        print(f"  Groups : {sorted(val_groups)}")
        print(f"  Frames : {val_count}")

        if test_groups:
            print("\nTest:")
            print(f"  Groups : {sorted(test_groups)}")
            print(f"  Frames : {test_count}")

        print("\nTotal:")
        print(f"  Groups : {len(set(train_groups + val_groups + test_groups))}")
        print(f"  Frames : {len(self.samples)}")
        print("=" * 60)

    def create_kfold_split(
        self,
        group_by: str = "video",
        n_folds: int = 4,
        fold_index: int = 0,
        test_ratio: float = 0.0,
        seed: int = 42,
        balance: bool = True,
        n_restarts: int = 30,
        balance_min_pixel_pct: float = 1.0,
        pin_exempt_classes=None,
        inner_validation=None,
    ):
        """Group-level K-fold split (see ``src.datasets.kfold``).

        Returns ``(train, validation, test)`` subsets of ``fold_index``; ``test`` is
        None when ``test_ratio`` is 0. The full plan is kept in ``self.kfold_plan``
        (evaluable classes per fold, pinned videos, coverage tables).
        """
        from torch.utils.data import Subset

        from src.datasets.kfold import resolve_kfold_splits

        indices, plan = resolve_kfold_splits(
            self,
            {
                "group_by": group_by,
                "n_folds": n_folds,
                "fold_index": fold_index,
                "test_ratio": test_ratio,
                "seed": seed,
                "balance": balance,
                "n_restarts": n_restarts,
                "balance_min_pixel_pct": balance_min_pixel_pct,
                "pin_exempt_classes": pin_exempt_classes,
                "inner_validation": inner_validation,
            },
        )
        self.kfold_plan = plan
        self.kfold_fold_index = int(fold_index)
        self._print_kfold_split(plan, int(fold_index))

        test = Subset(self, indices["test"]) if indices["test"] else None
        return Subset(self, indices["train"]), Subset(self, indices["validation"]), test

    @staticmethod
    def _print_kfold_split(plan, fold_index: int) -> None:
        groups = plan.groups_for(fold_index)
        row = plan.fold_table().iloc[fold_index]
        evaluable = plan.evaluable_classes(fold_index)

        print("\n" + "=" * 60)
        print(f"K-FOLD SPLIT (fold {fold_index + 1}/{plan.n_folds}, seed={plan.seed})")
        print("=" * 60)
        for split in ("train", "validation", "test"):
            if split == "test" and not groups["test"]:
                continue
            print(f"\n{split.capitalize()}:")
            print(f"  Groups : {groups[split]}")
            print(f"  Frames : {int(row[f'{split}_frames'])}")
        if plan.pinned:
            pinned = {
                plan.group_ids[g]: [plan.class_names[c] for c in classes]
                for g, classes in plan.pinned_reasons.items()
            }
            print(f"\nPinned to train (hold single-video classes): {pinned}")
        print(
            "\nEvaluated classes   : "
            f"{[n for n, ok in zip(plan.class_names, evaluable) if ok]}"
        )
        print(
            "NaN (not evaluable) : "
            f"{[n for n, ok in zip(plan.class_names, evaluable) if not ok]}"
        )
        print("=" * 60)

    @property
    def num_classes(self) -> int:
        return len(self.CLASS_NAMES)

    @property
    def class_names(self) -> list[str]:
        return self.CLASS_NAMES
