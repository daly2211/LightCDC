from torchvision import transforms

from lightcdc.augment import BrightnessScale, SyntheticFog


def build_eval_transform(cfg, corruption=None):
    data = cfg["data"]
    steps = [transforms.Resize((data["img_size"], data["img_size"]))]
    if corruption is not None:
        steps.append(corruption)
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=data["mean"], std=data["std"]),
    ])
    return transforms.Compose(steps)


def build_train_transform(cfg):
    data = cfg["data"]
    aug = cfg["augmentation"]
    steps = [transforms.Resize((data["img_size"], data["img_size"]))]

    policy = aug.get("policy", "none")
    if policy == "targeted":
        blur = aug["blur"]
        low_light = aug["low_light"]
        fog = aug["fog"]
        steps.extend([
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=blur["kernel_size"], sigma=tuple(blur["sigma"]))],
                p=blur["p"],
            ),
            transforms.RandomApply(
                [BrightnessScale(factor_range=tuple(low_light["brightness"]))],
                p=low_light["p"],
            ),
            transforms.RandomApply(
                [SyntheticFog(alpha_range=tuple(fog["alpha"]), color=tuple(fog["color"]))],
                p=fog["p"],
            ),
        ])
    elif policy != "none":
        raise ValueError(f"Unknown augmentation policy: {policy}")

    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=data["mean"], std=data["std"]),
    ])
    return transforms.Compose(steps)
