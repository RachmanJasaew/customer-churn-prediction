from sklearn.linear_model import LogisticRegression

def train_logistic_regression(X, y, class_weight=None):
    model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        class_weight=class_weight
    )
    model.fit(X, y)
    return model
