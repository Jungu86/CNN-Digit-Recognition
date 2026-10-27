import torch
import torchvision.datasets as dataset
import torchvision.transforms as transforms
import torch.utils.data as data_utils
from models.CNN import CNN

# 1. 数据加载与增强
train_transform = transforms.Compose([
    # 数据增强：让模型见过各种稍微变形、旋转的字，提高鲁棒性
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    # 标准化：让模型对线条粗细不敏感
    transforms.Normalize((0.1307,), (0.3081,)) 
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_data = dataset.MNIST(root="mnist", train=True, transform=train_transform, download=True)
test_data = dataset.MNIST(root="mnist", train=False, transform=test_transform, download=True)

train_loader = data_utils.DataLoader(dataset=train_data, batch_size=64, shuffle=True)
test_loader = data_utils.DataLoader(dataset=test_data, batch_size=64, shuffle=False)

# 2. 初始化
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"正在使用 {device} 进行训练。")
cnn = CNN().to(device)
loss_func = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.01)

# 3. 训练循环
for epoch in range(10):
    cnn.train()
    for index, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        outputs = cnn(images)
        loss = loss_func(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if index % 200 == 0: 
            print(f"Epoch: {epoch+1}, Batch: {index}, Loss: {loss.item():.4f}")

# 4. 测试集验证
cnn.eval() 
correct = 0
total = 0
with torch.no_grad(): 
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = cnn(images)
        _, predicted = outputs.max(1) 
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"测试集准确率: {100 * correct / total:.2f}%")

# 5. 保存模型
torch.save(cnn.state_dict(), "weights/mnist_cnn.pth")
print("模型已保存为 mnist_cnn.pth！")