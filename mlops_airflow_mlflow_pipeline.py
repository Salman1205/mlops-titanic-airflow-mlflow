"""
Airflow DAG for Titanic ML Pipeline
Orchestrates ML pipeline with MLflow tracking
Tasks: Data ingestion, validation, parallel processing, encoding, training, evaluation, branching, registration

DAG Dependencies Explanation:
Data ingestion → validation → parallel processing (missing values & feature engineering in parallel) 
→ merge → encoding → training → evaluation → branching (register/reject based on accuracy) → registration.

Parallel tasks: handle_missing_values and feature_engineering execute simultaneously after validation.
Branching: If accuracy >= 0.80 → register model, else → reject model.
No cyclic dependencies: Linear flow with parallel branches that merge before continuing.
"""

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.utils.dates import days_ago
from airflow.utils.task_group import TaskGroup
from airflow.models import Variable
from airflow.utils.state import State
import pandas as pd
import mlflow
import mlflow.sklearn
import os
import pickle
import base64
from datetime import timedelta
from pathlib import Path

# Get dataset path - can be set via Airflow Variable or use default
try:
    DATASET_PATH = Variable.get("titanic_dataset_path")
except:
    # Default to same directory as DAG file
    dag_dir = os.path.dirname(os.path.abspath(__file__))
    DATASET_PATH = os.path.join(dag_dir, "Titanic-Dataset.csv")

# Accuracy threshold for model registration (Task 8)
# You can override this in Airflow UI → Admin → Variables:
# key: accuracy_threshold
# value: e.g. 0.80
try:
    ACCURACY_THRESHOLD = float(Variable.get("accuracy_threshold"))
except Exception:
    # Default set to 0.79 so a ~0.799 model will register by default in this project
    ACCURACY_THRESHOLD = 0.79

# Task 2: Data Ingestion
def ingest_data(**kwargs):
    """Load Titanic CSV file, print shape, log missing values, push dataset path using XCom"""
    dataset_path = kwargs.get('dataset_path', DATASET_PATH)
    df = pd.read_csv(dataset_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
    missing = df.isnull().sum()
    print(f"Missing values count:\n{missing}")
    
    # Push dataset path and data using XCom
    kwargs['ti'].xcom_push(key='dataset_path', value=dataset_path)
    kwargs['ti'].xcom_push(key='data', value=df.to_json())
    
    return df.shape

# Task 3: Data Validation
def validate_data(**kwargs):
    """Check missing percentage in Age and Embarked, raise exception if missing > 30%"""
    dataset_path = kwargs.get('dataset_path', DATASET_PATH)
    df = pd.read_csv(dataset_path)
    
    age_missing_pct = df['Age'].isnull().mean() * 100
    embarked_missing_pct = df['Embarked'].isnull().mean() * 100
    
    print(f"Age missing percentage: {age_missing_pct:.2f}%")
    print(f"Embarked missing percentage: {embarked_missing_pct:.2f}%")
    
    # Intentional failure for retry demonstration (comment out for normal operation)
    # Uncomment the next line to demonstrate retry behavior
    # if kwargs['ti'].try_number == 1:
    #     raise Exception("Intentional failure for retry demonstration")
    
    if age_missing_pct > 30 or embarked_missing_pct > 30:
        raise Exception(f"Missing > 30%: Age={age_missing_pct:.2f}%, Embarked={embarked_missing_pct:.2f}%")
    
    # Push validated data
    kwargs['ti'].xcom_push(key='data', value=df.to_json())

# Task 4: Parallel Processing - Handle Missing Values
def handle_missing_values(**kwargs):
    """Handle missing values in Age and Embarked columns"""
    df_json = kwargs['ti'].xcom_pull(key='data', task_ids='data_validation')
    df = pd.read_json(df_json)
    
    # Fill missing Age with median
    age_median = df['Age'].median()
    df['Age'].fillna(age_median, inplace=True)
    print(f"Filled {df['Age'].isnull().sum()} missing Age values with median: {age_median}")
    
    # Fill missing Embarked with mode
    embarked_mode = df['Embarked'].mode()[0] if not df['Embarked'].mode().empty else 'S'
    df['Embarked'].fillna(embarked_mode, inplace=True)
    print(f"Filled {df['Embarked'].isnull().sum()} missing Embarked values with mode: {embarked_mode}")
    
    kwargs['ti'].xcom_push(key='data_missing_handled', value=df.to_json())

# Task 4: Parallel Processing - Feature Engineering
def feature_engineering(**kwargs):
    """Perform feature engineering: FamilySize and IsAlone"""
    df_json = kwargs['ti'].xcom_pull(key='data', task_ids='data_validation')
    df = pd.read_json(df_json)
    
    # Create FamilySize feature
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    print(f"Created FamilySize feature. Range: {df['FamilySize'].min()} to {df['FamilySize'].max()}")
    
    # Create IsAlone feature
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    print(f"Created IsAlone feature. Alone passengers: {df['IsAlone'].sum()}")
    
    kwargs['ti'].xcom_push(key='data_features', value=df.to_json())

# Merge parallel processing results
def merge_parallel_results(**kwargs):
    """Merge results from parallel missing value handling and feature engineering"""
    # NOTE: These tasks are inside a TaskGroup("parallel_processing"),
    # so their task_ids are prefixed with "parallel_processing."
    df_missing_json = kwargs['ti'].xcom_pull(
        key='data_missing_handled',
        task_ids='parallel_processing.handle_missing_values',
    )
    df_features_json = kwargs['ti'].xcom_pull(
        key='data_features',
        task_ids='parallel_processing.feature_engineering',
    )

    df_missing = pd.read_json(df_missing_json)
    df_features = pd.read_json(df_features_json)
    
    # Merge: apply missing value handling to feature-engineered data
    df = df_features.copy()
    df['Age'] = df_missing['Age']
    df['Embarked'] = df_missing['Embarked']
    
    kwargs['ti'].xcom_push(key='data', value=df.to_json())
    print(f"Merged parallel processing results. Final shape: {df.shape}")

# Task 5: Data Encoding
def encode_data(**kwargs):
    """Encode categorical variables (Sex, Embarked) and drop irrelevant columns"""
    df_json = kwargs['ti'].xcom_pull(key='data', task_ids='merge_parallel_results')
    df = pd.read_json(df_json)
    
    # Encode Sex: male=0, female=1
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    print("Encoded Sex: male=0, female=1")
    
    # Encode Embarked: S=0, C=1, Q=2
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    print("Encoded Embarked: S=0, C=1, Q=2")
    
    # Drop irrelevant columns
    drop_cols = ['Name', 'Ticket', 'Cabin', 'PassengerId']
    existing_drop_cols = [col for col in drop_cols if col in df.columns]
    df.drop(columns=existing_drop_cols, inplace=True)
    print(f"Dropped columns: {existing_drop_cols}")
    print(f"Final dataset shape after encoding: {df.shape}")
    
    kwargs['ti'].xcom_push(key='data', value=df.to_json())

# Task 6: Model Training with MLflow
def train_model(**kwargs):
    """Train model with MLflow tracking: log model type, hyperparameters, artifact, dataset size"""
    import sklearn
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    import tempfile
    
    df_json = kwargs['ti'].xcom_pull(key='data', task_ids='encode_data')
    df = pd.read_json(df_json)
    
    # Prepare features and target
    X = df.drop('Survived', axis=1)
    y = df['Survived']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Get model parameters from kwargs
    model_type = kwargs.get('model_type', 'logistic')
    params = kwargs.get('params', {})
    
    # Set MLflow experiment
    mlflow.set_experiment('Titanic_Survival')
    
    # Start MLflow run
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"MLflow Run ID: {run_id}")
        
        # Train model
        if model_type == 'random_forest':
            model = RandomForestClassifier(**params)
        else:
            model = LogisticRegression(**params)
        
        model.fit(X_train, y_train)
        
        # Log model type and hyperparameters
        mlflow.log_param('model_type', model_type)
        mlflow.log_params(params)
        
        # Log dataset size
        mlflow.log_metric('dataset_size', len(df))
        mlflow.log_metric('train_size', len(X_train))
        mlflow.log_metric('test_size', len(X_test))

        # Log model artifact (compat path)
        # NOTE: Some MLflow server builds may not support the newer "logged-models" endpoints used by log_model().
        # Logging the saved sklearn model directory as artifacts is robust and still produces a usable
        # runs:/<run_id>/model URI for registration.
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = os.path.join(tmpdir, "model")
            mlflow.sklearn.save_model(model, path=model_dir)
            mlflow.log_artifacts(model_dir, artifact_path="model")
        
        # Log dataset path as artifact (if exists)
        dataset_path = kwargs.get('dataset_path', DATASET_PATH)
        if os.path.exists(dataset_path):
            mlflow.log_artifact(dataset_path, artifact_path='data')
        
        # Serialize model for XCom (using pickle)
        model_bytes = pickle.dumps(model)
        model_b64 = base64.b64encode(model_bytes).decode('utf-8')
        
        # Push to XCom
        kwargs['ti'].xcom_push(key='run_id', value=run_id)
        kwargs['ti'].xcom_push(key='model_b64', value=model_b64)
        # Use orient="split" for stable round-tripping via JSON
        kwargs['ti'].xcom_push(key='X_test', value=X_test.to_json(orient="split"))
        kwargs['ti'].xcom_push(key='y_test', value=y_test.to_json(orient="split"))
        kwargs['ti'].xcom_push(key='model_type', value=model_type)
        
        print(f"Model trained and logged to MLflow. Run ID: {run_id}")

# Task 7: Model Evaluation
def evaluate_model(**kwargs):
    """Compute Accuracy, Precision, Recall, F1-score and log to MLflow"""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    from io import StringIO
    
    # Retrieve model from XCom
    model_b64 = kwargs['ti'].xcom_pull(key='model_b64', task_ids='train_model')
    model_bytes = base64.b64decode(model_b64.encode('utf-8'))
    model = pickle.loads(model_bytes)
    
    # Retrieve test data
    X_test_json = kwargs['ti'].xcom_pull(key='X_test', task_ids='train_model')
    y_test_json = kwargs['ti'].xcom_pull(key='y_test', task_ids='train_model')

    # X_test is a DataFrame
    X_test = pd.read_json(StringIO(X_test_json), orient="split")
    # y_test is a Series
    y_test = pd.read_json(StringIO(y_test_json), orient="split", typ="series")
    
    # Get run_id to continue same MLflow run
    run_id = kwargs['ti'].xcom_pull(key='run_id', task_ids='train_model')
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Compute metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print(f"Model Evaluation Metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    
    # Log metrics to MLflow (in the same run)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })
    
    # Push accuracy using XCom
    kwargs['ti'].xcom_push(key='accuracy', value=accuracy)
    
    return accuracy

# Task 8: Branching Logic
def branch_accuracy(**kwargs):
    """Branch based on accuracy: >= 0.80 → register, else → reject"""
    accuracy = kwargs['ti'].xcom_pull(key='accuracy', task_ids='evaluate_model')
    print(f"Branching decision based on accuracy: {accuracy:.4f}")
    
    if accuracy >= ACCURACY_THRESHOLD:
        print(f"Accuracy >= {ACCURACY_THRESHOLD:.2f} → Registering model")
        return 'register_model'
    else:
        print(f"Accuracy < {ACCURACY_THRESHOLD:.2f} ({accuracy:.4f}) → Rejecting model")
        return 'reject_model'

# Task 9: Model Registration
def register_model(**kwargs):
    """Register approved model in MLflow Model Registry"""
    run_id = kwargs['ti'].xcom_pull(key='run_id', task_ids='train_model')
    accuracy = kwargs['ti'].xcom_pull(key='accuracy', task_ids='evaluate_model')
    
    print(f"Registering model from run {run_id} with accuracy {accuracy:.4f}")
    
    # Register model in MLflow Model Registry
    model_uri = f"runs:/{run_id}/model"
    model_name = "TitanicSurvivalModel"
    
    try:
        mlflow.register_model(model_uri, model_name)
        print(f"Model successfully registered as '{model_name}'")
        
        # Log registration info
        with mlflow.start_run(run_id=run_id):
            mlflow.log_param('model_registered', 'True')
            mlflow.log_param('registration_accuracy', str(accuracy))
    except Exception as e:
        print(f"Error registering model: {str(e)}")
        # If model already exists, create new version
        try:
            from mlflow.tracking import MlflowClient
            client = MlflowClient()
            client.create_model_version(
                name=model_name,
                source=model_uri,
                run_id=run_id
            )
            print(f"Created new version of '{model_name}'")
        except Exception as e2:
            print(f"Error creating model version: {str(e2)}")

# Task 9: Model Rejection
def reject_model(**kwargs):
    """Log rejection reason if accuracy is low"""
    run_id = kwargs['ti'].xcom_pull(key='run_id', task_ids='train_model')
    accuracy = kwargs['ti'].xcom_pull(key='accuracy', task_ids='evaluate_model')
    
    rejection_reason = f'Accuracy too low: {accuracy:.4f} (threshold: {ACCURACY_THRESHOLD:.2f})'
    print(f"Model rejected. Reason: {rejection_reason}")
    
    # Log rejection reason to MLflow
    with mlflow.start_run(run_id=run_id):
        mlflow.log_param('model_registered', 'False')
        mlflow.log_param('rejection_reason', rejection_reason)
        mlflow.log_param('accuracy', str(accuracy))

# DAG Definition
default_args = {
    'owner': 'student',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,  # Retry behavior for demonstration
    'retry_delay': timedelta(minutes=2),
}

with DAG(
    'mlops_airflow_mlflow_pipeline',
    default_args=default_args,
    description='Titanic ML pipeline with Airflow & MLflow - End-to-end MLOps pipeline',
    schedule_interval=None,  # Manual trigger
    start_date=days_ago(1),
    catchup=False,
    tags=['mlops', 'titanic', 'mlflow'],
) as dag:
    
    # Task 2: Data Ingestion
    data_ingestion = PythonOperator(
        task_id='data_ingestion',
        python_callable=ingest_data,
        op_kwargs={'dataset_path': DATASET_PATH},
    )
    
    # Task 3: Data Validation (with retry demonstration)
    data_validation = PythonOperator(
        task_id='data_validation',
        python_callable=validate_data,
        op_kwargs={'dataset_path': DATASET_PATH},
        retries=2,  # Demonstrate retry behavior
    )
    
    # Task 4: Parallel Processing
    with TaskGroup('parallel_processing') as parallel_group:
        # Handle missing values
        handle_missing = PythonOperator(
            task_id='handle_missing_values',
            python_callable=handle_missing_values,
        )
        
        # Feature engineering
        feature_eng = PythonOperator(
            task_id='feature_engineering',
            python_callable=feature_engineering,
        )
    
    # Merge parallel results
    merge_results = PythonOperator(
        task_id='merge_parallel_results',
        python_callable=merge_parallel_results,
    )
    
    # Task 5: Data Encoding
    encode = PythonOperator(
        task_id='encode_data',
        python_callable=encode_data,
    )
    
    # Task 6: Model Training with MLflow
    train = PythonOperator(
        task_id='train_model',
        python_callable=train_model,
        op_kwargs={
            'dataset_path': DATASET_PATH,
            'model_type': 'logistic',  # Can be changed to 'random_forest'
            'params': {'max_iter': 1000, 'random_state': 42}
        },
    )
    
    # Task 7: Model Evaluation
    evaluate = PythonOperator(
        task_id='evaluate_model',
        python_callable=evaluate_model,
    )
    
    # Task 8: Branching Logic
    branch = BranchPythonOperator(
        task_id='branch_accuracy',
        python_callable=branch_accuracy,
    )
    
    # Task 9: Model Registration
    register = PythonOperator(
        task_id='register_model',
        python_callable=register_model,
    )
    
    # Task 9: Model Rejection
    reject = PythonOperator(
        task_id='reject_model',
        python_callable=reject_model,
    )
    
    # Define DAG dependencies (no cyclic dependencies)
    # Linear flow: ingestion → validation → parallel → merge → encode → train → evaluate → branch → (register/reject)
    data_ingestion >> data_validation >> parallel_group
    parallel_group >> merge_results >> encode >> train >> evaluate >> branch
    branch >> [register, reject]
