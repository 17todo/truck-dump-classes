import torch
import lightly_train

torch.set_default_dtype(torch.float32)
torch.set_default_tensor_type(torch.FloatTensor)
device = "cpu"
if torch.cuda.is_available() or torch.backends.mps.is_available():
    device = "cuda" if torch.cuda.is_available() else "mps"

if __name__ == "__main__":
    lightly_train.train(
        out="out/my_experiment",
        overwrite=True,
        devices="auto",
        data="dataset",
        model="torchvision/resnet18",
        method="distillationv1",
        method_args={
            "teacher": "dinov3/vits16",
            "teacher_url": "https://gitclone.com/download1/aliendao/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        },
        trainer_args={
            "callbacks": [],  # <==== 禁用 LR 监控，避免 float64
            "enable_checkpointing": True,
        }
    )
