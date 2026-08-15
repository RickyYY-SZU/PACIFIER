import pandas as pd
import matplotlib.pyplot as plt

# 读取当前目录下的 loss.csv 文件
# loss_data = pd.read_csv('Model_powerlaw/ModelVC_30_50.csv', header=None)
loss_data = pd.read_csv('Model_powerlaw/ModelVC_12_50.csv', header=None)

# 假设每行6688！
# 是一个损失值，取第一 列数据
loss_values = loss_data[0]

# 创建一个图表
plt.plot(loss_values)
plt.title('Loss Decrease Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)

# 显示图表
plt.show()
