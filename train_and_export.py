import yaml
import importlib
import pandas as pd
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import pickle
from sklearn.base import TransformerMixin

class DenseTransformer(TransformerMixin):
    def fit(self, X, y=None, **fit_params):
        return self

    def transform(self, X, y=None, **fit_params):
        return X.toarray()

#load dataset
df = pd.read_csv('notebooks\\spamham.csv')

TEXT_COLUMN = 'Message'
LABEL_COLUMN = 'Label'

#Encoding the labels(spam:1/ham:0) to numerical values
le = LabelEncoder()
df[LABEL_COLUMN] = le.fit_transform(df[LABEL_COLUMN])

X_train, X_test, y_train, y_test = train_test_split(df[TEXT_COLUMN], df[LABEL_COLUMN], test_size=0.2, random_state=42)

#load model.yaml
with open('config\\model.yaml', 'r') as f:
    config = yaml.safe_load(f)  

grid_config = config['grid_search']
model_config = config['model_selection']

best_model = None
best_score = 0
best_model_name = ""

#loop through each model defined in the model.yaml file
for model_key, model_def in model_config.items():
    class_name = model_def['class']
    module_name = model_def['module']
    param_grid = model_def['search_param_grid']
    module = importlib.import_module(module_name)

    model_class = getattr(importlib.import_module(module_name), class_name)

    requires_dense = class_name in ['GaussianNB']

    steps = [('tfidf', TfidfVectorizer(max_features=10000))]
    if requires_dense:
        steps.append(('to_dense', DenseTransformer()))
    steps.append(('clf', model_class()))
    pipeline = Pipeline(steps)

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid={f'clf__{k}': v for k, v in param_grid.items()},
        cv=grid_config['params']['cv'],
        verbose=grid_config['params']['verbose'],
        n_jobs=1
    )

    print(f'\nTraining  model: {class_name})')
    grid_search.fit(X_train, y_train)
    print(f'Best score for {class_name}: {grid_search.best_score_}')

    if grid_search.best_score_ > best_score:
        best_score = grid_search.best_score_
        best_model = grid_search.best_estimator_
        best_model_name = class_name

# Save the best model to a file
import os
os.makedirs('artifacts', exist_ok=True)
with open('artifacts/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print(f'\nBest model: {best_model_name} with score: {best_score}')
print(f'Best model saved to artifacts/best_model.pkl')