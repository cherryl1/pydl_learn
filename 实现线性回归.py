import numpy as np

# 线性回归训练的目标是找一组theta，使平方损失最小
# 也就是让预测模型与真实值整体差距最小的参数
# 但它只代表该损失下的最优,不等于真实因果
# 构造数据

# reshape(-1,1)
# 改变形状,-1:行数自动推断,1:列为1
# X在reshape后形状是(5,1)
# 简单线性回归只有一个特征,但scikit-learn和矩阵运算通常要求输入是二维

X = np.array([1, 2, 3, 4, 5], dtype=float).reshape(-1, 1)
y = np.array([3, 5, 7, 9, 11], dtype=float)

# 添加截距项，变成 [[1, x1], [1, x2], ...]
# np.c表示按列拼接
# np.ones(X),X就是在X面前增加长度为X的一列1的数据
# 比如np.ones(3)就是 [1,1,1]
# 这一列1对应线性回归中的截距b

X_b = np.c_[np.ones(len(X)), X]

# 最小二乘解
# .T表示矩阵转置
# @表示矩阵乘法
# np.linalg.solve(A,b)表示解线性方程组Ax=b
# A=(X_b.T@X_b) b=X_b.T@y
# (X_b.T@X_b)*theta=X_b.T@y
# theta就是参数
theta = np.linalg.solve(X_b.T @ X_b, X_b.T @ y)

intercept = theta[0]
coef = theta[1:]

print("截距:", intercept)
print("权重:", coef)

# 预测
y_pred = X_b @ theta
print("预测值:", y_pred)