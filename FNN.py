from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layer import Dense
#load data
iris=load_iris
x=iris.data
y=iris.target
#preprocess
scaler=StandardScaler()
x_scaled=scaler.fit_transform(x)
#one-hot encoding
from tensorflow.keras.utils import to_categorical
y_encoded=to_categorical(y)
#split
x_train,x_test,y_train,y_test=train_test_split(x_scaled,y_encoded,test_size=0.2)
#Build FNN
model=Sequential()
model.add(Dense(10,input_dim=4,activatation='relu'))
model.add(Dense(3,activation='softmax'))
#compile
model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
model.fit(x_train,y_train,epochs=50,verbose=0)
#Evaluate
loss,acc = model.evaluate(x_test,y_test)
print(f"Accuracy: { acc:.2f}")