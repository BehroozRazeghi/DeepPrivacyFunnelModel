import torchvision.transforms as T


# def create_transform(config):
#     """
#     Create a transform based on the provided configuration.
#
#     :param config: A dictionary containing the configuration for the transform.
#     :return: A torchvision.transforms.Compose object representing the composed transform.
#     """
#     transforms_list = []
#
#     if config.get('resize'):
#         transforms_list.append(T.Resize(config['resize']))
#
#     if config.get('center_crop'):
#         transforms_list.append(T.CenterCrop(config['center_crop']))
#
#     if config.get('random_crop'):
#         transforms_list.append(T.RandomCrop(config['random_crop']))
#
#     if config.get('random_horizontal_flip'):
#         transforms_list.append(T.RandomHorizontalFlip())
#
#     if config.get('grayscale'):
#         transforms_list.append(T.Grayscale())
#
#     if config.get('to_tensor'):
#         transforms_list.append(T.ToTensor())
#
#     if config.get('normalize'):
#         mean = config['normalize']['mean']
#         std = config['normalize']['std']
#         transforms_list.append(T.Normalize(mean, std))
#
#     if config.get('random_rotation'):
#         degrees = config['random_rotation']['degrees']
#         interpolation = config['random_rotation'].get('interpolation')
#         expand = config['random_rotation'].get('expand', False)
#         center = config['random_rotation'].get('center')
#         transforms_list.append(T.RandomRotation(degrees, interpolation=interpolation, expand=expand, center=center))
#
#     if config.get('random_vertical_flip'):
#         transforms_list.append(T.RandomVerticalFlip())
#
#     if config.get('color_jitter'):
#         brightness = config['color_jitter'].get('brightness', 0)
#         contrast = config['color_jitter'].get('contrast', 0)
#         saturation = config['color_jitter'].get('saturation', 0)
#         hue = config['color_jitter'].get('hue', 0)
#         transforms_list.append(T.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue))
#
#     return T.Compose(transforms_list)


def create_transform(config, subdataset_name=None, dataset_split=None):
    """
    Create a transform based on the provided configuration.

    :param config: A dictionary containing the configuration for the transform.
    :param subdataset_name: Optional string indicating the subdataset name, if any.
    :param dataset_split: Optional string indicating the dataset split (e.g., 'train', 'val', 'test').
    :return: A torchvision.transforms.Compose object representing the composed transform.
    """
    if dataset_split is not None and dataset_split in config:
        config = config[dataset_split]

    transforms_list = []

    for transform_config in config:
        key, value = next(iter(transform_config.items()))

        if value is None:
            continue

        if key == 'resize':
            transforms_list.append(T.Resize((value, value)))
        elif key == 'center_crop':
            transforms_list.append(T.CenterCrop(value))
        elif key == 'random_crop':
            transforms_list.append(T.RandomCrop(value))
        elif key == 'random_horizontal_flip':
            transforms_list.append(T.RandomHorizontalFlip())
        elif key == 'grayscale':
            transforms_list.append(T.Grayscale())
        elif key == 'to_tensor':
            transforms_list.append(T.ToTensor())
        elif key == 'normalize':
            if subdataset_name is not None and subdataset_name in value:
                mean_std = value[subdataset_name]
                if dataset_split is not None and dataset_split in mean_std:
                    mean = mean_std[dataset_split]['mean']
                    std = mean_std[dataset_split]['std']
                else:
                    mean = mean_std['mean']
                    std = mean_std['std']
            else:
                mean = value['mean']
                std = value['std']
            transforms_list.append(T.Normalize(mean, std))
        elif key == 'random_rotation':
            degrees = value['degrees']
            interpolation = value.get('interpolation')
            expand = value.get('expand', False)
            center = value.get('center')
            transforms_list.append(T.RandomRotation(degrees, interpolation=interpolation, expand=expand, center=center))
        elif key == 'random_vertical_flip':
            transforms_list.append(T.RandomVerticalFlip())
        elif key == 'color_jitter':
            brightness = value.get('brightness', 0)
            contrast = value.get('contrast', 0)
            saturation = value.get('saturation', 0)
            hue = value.get('hue', 0)
            transforms_list.append(T.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue))

    return T.Compose(transforms_list)


# def create_contrastive_transforms(config):
#     transforms_list = []
#
#     if config.get('resize'):
#         transforms_list.append(T.Resize(config['resize']))
#
#     if config.get('random_crop'):
#         transforms_list.append(T.RandomResizedCrop(config['random_crop']))
#
#     if config.get('random_horizontal_flip'):
#         transforms_list.append(T.RandomHorizontalFlip())
#
#     if config.get('random_rotation'):
#         transforms_list.append(T.RandomRotation(config['random_rotation']))
#
#     if config.get('color_jitter'):
#         brightness = config['color_jitter'].get('brightness', 0)
#         contrast = config['color_jitter'].get('contrast', 0)
#         saturation = config['color_jitter'].get('saturation', 0)
#         hue = config['color_jitter'].get('hue', 0)
#         transforms_list.append(T.ColorJitter(brightness, contrast, saturation, hue))
#
#     if config.get('grayscale'):
#         transforms_list.append(T.RandomGrayscale())
#
#     if config.get('gaussian_blur'):
#         transforms_list.append(T.GaussianBlur(config['gaussian_blur']))
#
#     if config.get('to_tensor'):
#         transforms_list.append(T.ToTensor())
#
#     if config.get('normalize'):
#         mean = config['normalize']['mean']
#         std = config['normalize']['std']
#         transforms_list.append(T.Normalize(mean, std))
#
#     return T.Compose(transforms_list)

def create_contrastive_transforms(config):
    transforms_list = []

    for key, value in config.items():
        if value is None:
            continue

        if key == 'resize':
            transforms_list.append(T.Resize(value))
        elif key == 'random_crop':
            transforms_list.append(T.RandomResizedCrop(value))
        elif key == 'random_horizontal_flip':
            transforms_list.append(T.RandomHorizontalFlip())
        elif key == 'random_rotation':
            transforms_list.append(T.RandomRotation(value))
        elif key == 'color_jitter':
            brightness = value.get('brightness', 0)
            contrast = value.get('contrast', 0)
            saturation = value.get('saturation', 0)
            hue = value.get('hue', 0)
            transforms_list.append(T.ColorJitter(brightness, contrast, saturation, hue))
        elif key == 'grayscale':
            transforms_list.append(T.RandomGrayscale())
        elif key == 'gaussian_blur':
            transforms_list.append(T.GaussianBlur(value))
        elif key == 'to_tensor':
            transforms_list.append(T.ToTensor())
        elif key == 'normalize':
            mean = value['mean']
            std = value['std']
            transforms_list.append(T.Normalize(mean, std))

    return T.Compose(transforms_list)
