# 🚀Spam Ham Detection


## 📝Overview
A complete, modular Natural Language Processing (NLP) pipeline built to classify text messages as "Spam" or "Ham". This project encompasses the entire machine learning lifecycle, from automated database ingestion to cloud-based model deployment and real-time inference via a REST API.


## ✨Key Features
* **Modular ML Architecture:** Separation of concerns across data ingestion, validation, transformation, training, and evaluation.
* **Algorithm Optimization:** Implements hyperparameter tuning (GridSearchCV) across models like `LinearSVC` and `Naive Bayes` to balance high accuracy with computational efficiency for sparse text matrices.
* **Cloud Integration:** Automatically evaluates the best model and securely pushes the serialized `.pkl` artifact to AWS S3.
* **Live Inference API:** A FastAPI backend seamlessly retrieves the cloud-hosted model to serve real-time predictions to a custom web interface.


## 🎯Problem statement

In this data science project, a machine learning system is built which will be able detect whether any text is spam or not. Spam means the text which are generally used when it's a spam. Ham means the text which is not a spam and it's clean. In our real life we often see the spam messages, be it in mails or in sms. So in this project, a system is built which will detect the spam and ham texts and will be classifying them as spam and ham. 


## Solution Proposed

Now the question is how to dynamically predict the type of the text ?. One of the approaches which we can use of machine learning approach, where we can detect the text based on the texts we have and predict the text type based on the domain knowledge and leverage previous text data to predict the text type.


## 🛠️Tech Stack Used

1. Python
2. FastAPI
3. Machine learning algorithms
4. Docker
5. MongoDB


## Infrastructure required

1. AWS S3
2. Github Actions


## ⚙️Pipeline Architecture

1. **Data Ingestion:**  Connects to a MongoDB cluster to pull raw text data and splits it into training and testing sets.
2. **Data Validation:**  Verifies dataset schema and column integrity.
3. **Data Transformation:**  Cleanses text and converts it into numerical features using a TF-IDF Vectorizer.
4. **Model Training:**  Tests multiple algorithms using Grid Search Cross-Validation to find the optimal hyperparameters.
5. **Model Evaluation:**  Translates string labels to evaluate the trained model against a baseline. If it passes, it proceeds to deployment.
6. **Model Pusher:**  Uploads the champion `model.pkl` artifact directly to an AWS S3 bucket.



## How to run

Before you run this project make sure you have MongoDB Atlas account and you have the shipping dataset into it.

Step 1. Cloning the repository.

<!-- ```

git clone https://github.com/Machine-Learning-01/spam_ham_detection.git

``` -->

Step 2. Create a Virtual Environment.

```

python -m venv .venv

```

```

.venv\Scripts\Activate

```

Step 3. Install the requirements

```

pip install -r requirements.txt

```

Step 4. Export the environment variable

```bash
MONGODB_URL_KEY = "MONGO_DB_URL"
AWS_ACCESS_KEY_ID_ENV_KEY = "AWS_ACCESS_KEY_ID"
AWS_SECRET_ACCESS_KEY_ENV_KEY = "AWS_SECRET_ACCESS_KEY"
AWS_DEFAULT_REGION = "AWS_DEFAULT_REGION"
```

Step 5. Run the application server

```

python app.py

```

Step 6. Train application

```bash

http://local1ost:5001/train

```

Step 7. Prediction application

```bash

http://localhost:5001/predict

```

## Run locally

1. Check if the Dockerfile is available in the project directory
2. Build the Docker image
3. Run the Docker container
4. Verify the container is running
5. Access the application
6. Stop the container
```

docker build --build-arg AWS_ACCESS_KEY_ID=<AWS_ACCESS_KEY_ID> --build-arg AWS_SECRET_ACCESS_KEY=<AWS_SECRET_ACCESS_KEY> --build-arg AWS_DEFAULT_REGION=<AWS_DEFAULT_REGION> --build-arg MONGODB_URL=<MONGODB_URL> . 

```

3. Run the Docker image

```

docker run -d -p 5001:5001 <IMAGE_NAME>

```




## Models Used

* [MultinomialNB](http://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html)
* [GaussianNB](http://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html)
* [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)

From these above models after hyperparameter optimization one model is going to be used by the system itself.

* GridSearchCV is used for Hyperparameter Optimization in the pipeline.

## 📁`src` is the main package folder which contains

**Components** : Contains all components of Machine Learning Project

- Data Ingestion
- Data Validation
- Data Transformation
- Model Trainer
- Model Evaluation
- Model Pusher

**Custom Logger and Exceptions** are used in the Project for better debugging purposes.

## 👨‍💻Author
Farhan Ahmad Khan

- GitHub: [Farhan Ahmad Khan](https://github.com/farhank1212)
- LinkedIn: [Farhan Ahmad Khan](https://www.linkedin.com/in/farhankhan121202)
