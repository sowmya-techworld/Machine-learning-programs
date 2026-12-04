import numpy as np
import matplotlib.pyplot as plt

X=np.linspace(-5,5,200)

Step =np.where(X >=0,1,0)
Sigmoid =1/(1+np.exp(-X))
Tanh =np.tanh(X)
Relu =np.maximum (0,X)

plt.plot(X,Step,label="Step")
plt.plot(X,Sigmoid,label="Sigmoid")
plt.plot(X,Tanh,label="Tanh")
plt.plot(X,Relu,label="ReLu")

plt.title("Activation Functions")
plt.xlabel("X")
plt.ylabel("f(X)")
plt.title("Activation Functions")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("activation_functions_short.png")
plt.show()

