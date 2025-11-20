import numpy as np 
from sklearn.linear_model import LinearRegression
from sklearn.metrics  import mean_absolute_error,mean_squared_error,r2_score
import joblib
import matplotlib.pyplot as plt


def train_linear_regression(X_train,y_train):
    model = LinearRegression()
    model.fit(X_train,y_train)
    return model


def evaluate_model(model,X_test,y_test):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test,y_pred)
    rmse = np.sqrt(mean_squared_error(y_test,y_pred))
    r2 = r2_score(y_test,y_pred)

    return {'mae':mae, 'rmse':rmse,'r2':r2, 'y_pred':y_pred}

def save_model(model,path='hosue_price_lr.pkl'):
    joblib.dump(model,path )

def plot_actual_vs_predicted(y_test,y_pred,path="actual_vs_predicted.png"):
    plt.figure(figsize=(6,6))
    plt.scatter(y_test,y_pred,alpha=0.7)
    min_v = min(y_test.min(), y_pred.min())
    max_v = max(y_test.max(), y_pred.max())
    plt.plot([min_v, max_v], [min_v, max_v], color='red', linestyle='--')
    plt.xlabel('Actual MEDV')
    plt.ylabel('Predicted MEDV')
    plt.title('Actual vs Predicted — Linear Regression')
    plt.savefig(path, bbox_inches='tight')
    plt.close()   