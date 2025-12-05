import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


def build_model_with_softmax(device: torch.device) -> torch.nn.Module:
    """
    Создаёт предобученную ResNet152 и добавляет в конец слой Softmax(dim=1),
    чтобы выходом модели были вероятности классов.
    """
    # Загружаем предобученную модель ResNet152
    model = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1)

    # Оборачиваем в последовательность и добавляем Softmax
    model = nn.Sequential(
        model,                # исходная ResNet152 (логиты)
        nn.Softmax(dim=1)     # конвертация логитов в вероятности
    )

    model.to(device)
    model.eval()
    return model


def export_to_onnx(model: torch.nn.Module,
                   device: torch.device,
                   onnx_path: str = "triton/models/classifier_onnx/1/model.onnx") -> None:
    """
    Экспортирует переданную модель в формат ONNX.
    """
    # Пример входного тензора (динамический размер батча будет задан через dynamic_axes)
    dummy_input = torch.randn(1, 3, 224, 224, device=device)

    # Экспорт в ONNX
    with torch.no_grad():
        torch.onnx.export(
            model,                  # модель PyTorch
            dummy_input,            # пример входных данных
            onnx_path,              # путь для сохранения ONNX файла
            export_params=True,     # экспортировать обученные параметры
            opset_version=14,       # версия ONNX операторов
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"},
            },
            training=torch.onnx.TrainingMode.EVAL,
            use_external_data_format=False,
        )

    print(f"Модель с Softmax успешно экспортирована в ONNX: {onnx_path}")


def main():
    # Устройство
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # (Необязательно) Препроцессинг, если захочется протестировать модель перед экспортом
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Собираем модель с Softmax
    model = build_model_with_softmax(device)

    # При желании можно раскомментировать этот блок для быстрого теста на изображении
    # from matplotlib import pyplot as plt
    # with open("imagenet_classes.txt") as f:
    #     class_names = [line.strip() for line in f.readlines()]
    #
    # img = Image.open("test_images/1.jpg")
    # img_tensor = preprocess(img).unsqueeze(0).to(device)
    # with torch.no_grad():
    #     probs = model(img_tensor).cpu()
    # top_prob, top_class = torch.topk(probs, 1)
    # top_prob = top_prob.item()
    # top_class = top_class.item()
    # print(f"Predicted: {class_names[top_class]} ({top_prob * 100:.3f}%)")

    # Экспорт в ONNX
    export_to_onnx(model, device)


if __name__ == "__main__":
    main()


