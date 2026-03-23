from torch.utils.data import DataLoader


def create_dataloaders(cfg, attribute_names, train_dataset, val_dataset, test_dataset):
    train_loaders = {}
    test_loaders = {}
    val_loaders = {}

    for attribute_name in attribute_names:
        train_loaders[attribute_name] = DataLoader(
            train_dataset,  # Remove the indexing with attribute_name
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers
        )

        test_loaders[attribute_name] = DataLoader(
            test_dataset,  # Remove the indexing with attribute_name
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers
        )

        val_loaders[attribute_name] = DataLoader(
            val_dataset,  # Remove the indexing with attribute_name
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers
        )

    return train_loaders, val_loaders, test_loaders


# def create_dataloaders(cfg, attribute_names, train_dataset, val_dataset, test_dataset):
#     train_loaders = {}
#     test_loaders = {}
#     val_loaders = {}
#
#     for attribute_name in attribute_names:
#         train_loaders[attribute_name] = DataLoader(
#             train_dataset[attribute_name],
#             batch_size=cfg.experiments.batch_size,
#             shuffle=True,
#             num_workers=cfg.experiments.num_workers
#         )
#
#         test_loaders[attribute_name] = DataLoader(
#             test_dataset[attribute_name],
#             batch_size=cfg.experiments.batch_size,
#             shuffle=False,
#             num_workers=cfg.experiments.num_workers
#         )
#
#         val_loaders[attribute_name] = DataLoader(
#             val_dataset[attribute_name],
#             batch_size=cfg.experiments.batch_size,
#             shuffle=False,
#             num_workers=cfg.experiments.num_workers
#         )
#
#     return train_loaders, val_loaders, test_loaders


# def create_dataloaders(cfg, attribute_names, train_dataset, val_dataset, test_dataset):
#     train_loaders = {}
#     test_loaders = {}
#     val_loaders = {}
#
#     for attribute_name in attribute_names:
#         train_loaders[attribute_name] = DataLoader(
#             train_dataset[attribute_name],
#             batch_size=cfg.experiments.batch_size,
#             shuffle=True,
#             num_workers=cfg.experiments.num_workers
#         )
#
#         test_loaders[attribute_name] = DataLoader(
#             test_dataset[attribute_name],
#             batch_size=cfg.experiments.batch_size,
#             shuffle=False,
#             num_workers=cfg.experiments.num_workers
#         )
#
#         val_loaders[attribute_name] = DataLoader(
#             val_dataset[attribute_name],
#             batch_size=cfg.experiments.batch_size,
#             shuffle=False,
#             num_workers=cfg.experiments.num_workers
#         )
#
#     return train_loaders, val_loaders, test_loaders


# def create_dataloaders(cfg, attribute_names, train_dataset, val_dataset, test_dataset, transforms):
#     train_loaders = {}
#     test_loaders = {}
#     val_loaders = {}
#
#     for attribute_name in attribute_names:
#         train_transform = transforms[attribute_name]['train']
#         test_transform = transforms[attribute_name]['test']
#         val_transform = transforms.get(attribute_name, {}).get('val', test_transform)
#
#         train_loaders[attribute_name] = DataLoader(
#             train_dataset[attribute_name].apply_transform(train_transform),
#             batch_size=cfg.experiments.batch_size,
#             shuffle=True,
#             num_workers=cfg.experiments.num_workers
#         )
#
#         test_loaders[attribute_name] = DataLoader(
#             test_dataset[attribute_name].apply_transform(test_transform),
#             batch_size=cfg.experiments.batch_size,
#             shuffle=False,
#             num_workers=cfg.experiments.num_workers
#         )
#
#         val_loaders[attribute_name] = DataLoader(
#             val_dataset[attribute_name].apply_transform(val_transform),
#             batch_size=cfg.experiments.batch_size,
#             shuffle=False,
#             num_workers=cfg.experiments.num_workers
#         )
#
#     return train_loaders, val_loaders, test_loaders

