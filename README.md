# MLOps Assignment #02 - Titanic Survival Prediction Pipeline

## Overview
This project implements an end-to-end Machine Learning pipeline using Apache Airflow for orchestration and MLflow for experiment tracking and model registry. The pipeline predicts survival using the Titanic dataset.

## Architecture
- **Apache Airflow**: Orchestrates the ML workflow using DAGs
- **MLflow**: Manages experiment tracking and model registry
- **Scikit-learn**: Machine learning models (Logistic Regression, Random Forest)

## Project Structure
```
Mlops_Asg2/
├── mlops_airflow_mlflow_pipeline.py  # Main DAG file
├── Titanic-Dataset.csv                # Dataset
├── requirements.txt                    # Python dependencies
└── README.md                          # This file
```

## Prerequisites
- Python 3.8 or higher
- Apache Airflow installed and configured
- MLflow server running (optional, can use local tracking)

## Quick Start (Windows)

If you're on Windows and just want to get started quickly:

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Initialize Airflow database (Airflow 2.x)
airflow db migrate

# 3. Create admin user
airflow users create --username admin --firstname Admin --lastname User --role Admin --email admin@example.com --password admin

# 4. Copy DAG to Airflow DAGs folder (default location)
Copy-Item mlops_airflow_mlflow_pipeline.py "$env:USERPROFILE\airflow\dags\"

# 5. Start Airflow (in two separate PowerShell windows)
# Window 1:
airflow webserver --port 8080

# Window 2:
airflow scheduler

# 6. Access Airflow UI at http://localhost:8080
# Login: admin / admin
# Find and trigger: mlops_airflow_mlflow_pipeline

# 7. Start MLflow UI (optional, in another window)
mlflow ui
# Access at http://localhost:5000
```

## Installation

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Up Apache Airflow

#### Initialize Airflow Database
**For Airflow 2.x (Current Version):**
```bash
# Windows PowerShell
airflow db migrate

# Linux/Mac
airflow db migrate
```

**Note:** In Airflow 2.x, `db init` has been replaced with `db migrate`. If you get an error about the database not existing, you may need to run `airflow db reset` first (this will delete existing data).

#### Create Airflow User
**Windows PowerShell:**
```powershell
airflow users create --username admin --firstname Admin --lastname User --role Admin --email admin@example.com --password admin
```

**Linux/Mac:**
```bash
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com \
    --password admin
```

#### Set Airflow Home (if needed)
**Windows PowerShell:**
```powershell
$env:AIRFLOW_HOME = "C:\path\to\airflow\home"
```

**Linux/Mac:**
```bash
export AIRFLOW_HOME=/path/to/airflow/home
```

**Note:** On Windows, Airflow defaults to `%USERPROFILE%\airflow` (usually `C:\Users\YourUsername\airflow`)

#### Copy DAG File to Airflow DAGs Folder
**Windows PowerShell:**
```powershell
# Find your DAGs folder (usually in %USERPROFILE%\airflow\dags or check airflow.cfg)
Copy-Item mlops_airflow_mlflow_pipeline.py "$env:USERPROFILE\airflow\dags\"
```

**Linux/Mac:**
```bash
# Find your Airflow DAGs folder (usually in airflow.cfg or AIRFLOW_HOME/dags)
cp mlops_airflow_mlflow_pipeline.py $AIRFLOW_HOME/dags/
```

### 3. Set Up MLflow (Optional - for remote tracking)

#### Option A: Local MLflow (Default)
MLflow will use local file system for tracking. No additional setup needed.

#### Option B: MLflow Server
**Windows PowerShell:**
```powershell
# Start MLflow server
mlflow server --host 0.0.0.0 --port 5000

# Set tracking URI in your environment
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
```

**Linux/Mac:**
```bash
# Start MLflow server
mlflow server --host 0.0.0.0 --port 5000

# Set tracking URI in your environment or DAG
export MLFLOW_TRACKING_URI=http://localhost:5000
```

### 4. Configure Dataset Path (Optional)
If your dataset is in a different location, set Airflow Variable:

**Via Airflow UI:**
1. Go to Admin → Variables → Add
2. Key: `titanic_dataset_path`
3. Value: Full path to your CSV file (e.g., `C:\Users\Salman\Downloads\Mlops_Asg2\Titanic-Dataset.csv`)

**Or via CLI:**
```powershell
# Windows PowerShell
airflow variables set titanic_dataset_path "C:\Users\Salman\Downloads\Mlops_Asg2\Titanic-Dataset.csv"

# Linux/Mac
airflow variables set titanic_dataset_path "/full/path/to/Titanic-Dataset.csv"
```

**Note:** The DAG will automatically use the dataset in the same directory if the variable is not set.

## Running the Pipeline

### 1. Start Airflow Components

**Windows PowerShell:**
```powershell
# Terminal 1: Start Airflow Webserver
airflow webserver --port 8080

# Terminal 2: Start Airflow Scheduler (open a new PowerShell window)
airflow scheduler
```

**Linux/Mac:**
```bash
# Terminal 1: Start Airflow Webserver
airflow webserver --port 8080

# Terminal 2: Start Airflow Scheduler (open a new terminal)
airflow scheduler
```

**Note:** On Windows, you may see warnings about `fcntl` module and auth manager. These are normal and won't prevent Airflow from working. The warnings about Windows support are informational only.

### 2. Access Airflow UI
Open your browser and navigate to: `http://localhost:8080`
- Username: admin (or your created user)
- Password: admin (or your set password)

### 3. Trigger the DAG
1. Go to Airflow UI → DAGs
2. Find `mlops_airflow_mlflow_pipeline`
3. Toggle it ON (if not already enabled)
4. Click "Trigger DAG" button

### 4. Monitor Execution
- **Graph View**: Visualize DAG structure and task dependencies
- **Tree View**: See execution history
- **Logs**: Click on any task to view detailed logs

### 5. Run Multiple Experiments (Task 10)
To compare different hyperparameters, trigger the DAG multiple times with different parameters:

#### Method 1: Modify DAG File
Edit `mlops_airflow_mlflow_pipeline.py` and change the `train` task parameters:
```python
train = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    op_kwargs={
        'dataset_path': DATASET_PATH,
        'model_type': 'random_forest',  # Change to 'random_forest'
        'params': {'n_estimators': 100, 'max_depth': 10, 'random_state': 42}
    },
)
```

#### Method 2: Use Airflow Variables
Set variables before each run:
```bash
airflow variables set model_type "random_forest"
airflow variables set model_params '{"n_estimators": 100, "max_depth": 10}'
```

### 6. View MLflow Experiments
```bash
# If using local MLflow
mlflow ui

# Access MLflow UI at http://localhost:5000
```

## DAG Structure and Task Dependencies

### Task Flow:
1. **data_ingestion** → Loads CSV, prints shape, logs missing values
2. **data_validation** → Validates missing percentages, raises exception if > 30%
3. **parallel_processing** (TaskGroup):
   - **handle_missing_values** → Fills missing Age and Embarked
   - **feature_engineering** → Creates FamilySize and IsAlone features
   - Both tasks run in parallel after validation
4. **merge_parallel_results** → Merges results from parallel tasks
5. **encode_data** → Encodes categorical variables, drops irrelevant columns
6. **train_model** → Trains model with MLflow tracking
7. **evaluate_model** → Computes metrics, logs to MLflow
8. **branch_accuracy** → Branches based on accuracy threshold (0.80)
9. **register_model** OR **reject_model** → Registers or rejects based on accuracy

### No Cyclic Dependencies:
The DAG follows a linear flow with parallel branches that merge before continuing. No task depends on a future task.

## Demonstrating Retry Behavior

To demonstrate retry behavior, uncomment the intentional failure in `validate_data` function:
```python
# In validate_data function, uncomment:
if kwargs['ti'].try_number == 1:
    raise Exception("Intentional failure for retry demonstration")
```

This will cause the task to fail on the first attempt and succeed on retry.

## MLflow Experiment Comparison

After running the DAG at least 3 times with different hyperparameters:

1. Open MLflow UI: `mlflow ui` or access your MLflow server
2. Navigate to "Titanic_Survival" experiment
3. Compare runs:
   - View metrics (accuracy, precision, recall, F1-score)
   - Compare hyperparameters
   - Identify best-performing model
4. Check Model Registry for registered models

## Troubleshooting

### Issue: DAG not appearing in Airflow UI
- Check DAGs folder path in `airflow.cfg` (usually `%USERPROFILE%\airflow\dags` on Windows)
- Ensure DAG file is in the correct location
- Check for syntax errors: `python mlops_airflow_mlflow_pipeline.py`
- Restart Airflow scheduler
- On Windows, ensure file path uses forward slashes or escaped backslashes in the DAG file

### Issue: Windows-specific warnings
- Warnings about `fcntl` module and auth manager are normal on Windows
- These don't prevent Airflow from functioning
- The `SimpleAuthManager` warning is informational and won't block the webserver

### Issue: Import errors
- Ensure all packages are installed: `pip install -r requirements.txt`
- Check Python version compatibility

### Issue: MLflow tracking errors
- Ensure MLflow is installed: `pip install mlflow`
- Check MLFLOW_TRACKING_URI if using remote server
- Verify write permissions for local MLflow directory

### Issue: Dataset not found
- Check dataset path in DAG file or Airflow Variable
- Ensure absolute path is used
- Verify file exists and is readable

### Issue: Model registration fails
- Ensure MLflow run completed successfully
- Check MLflow server is running (if using remote)
- Verify model artifact was logged correctly

## Deliverables Checklist

- [x] DAG Python file (`mlops_airflow_mlflow_pipeline.py`)
- [x] Titanic dataset (`Titanic-Dataset.csv`)
- [x] requirements.txt file
- [ ] Screenshots of Airflow UI (Graph view, logs, retry evidence) - *To be captured*
- [ ] Screenshots of MLflow UI (experiments, runs comparison, model registry) - *To be captured*
- [ ] Technical report (3-4 pages) - *To be written*

## Assignment Tasks Completed

- [x] **Task 1**: DAG Design with parallel tasks and branching logic
- [x] **Task 2**: Data Ingestion with shape, missing values, XCom push
- [x] **Task 3**: Data Validation with missing percentage check and retry
- [x] **Task 4**: Parallel Processing (missing values & feature engineering)
- [x] **Task 5**: Data Encoding (categorical variables)
- [x] **Task 6**: Model Training with MLflow (logging parameters, artifacts)
- [x] **Task 7**: Model Evaluation (all metrics logged to MLflow)
- [x] **Task 8**: Branching Logic (accuracy-based registration/rejection)
- [x] **Task 9**: Model Registration (MLflow Model Registry)
- [x] **Task 10**: Experiment Comparison (run DAG 3+ times with different params)

## Notes

- The DAG uses relative paths that can be configured via Airflow Variables
- Model serialization uses pickle for XCom compatibility
- MLflow runs are tracked locally by default (can be configured for remote server)
- All tasks include proper error handling and logging
- Retry behavior is demonstrated through Airflow's retry mechanism

## Author
Student - MLOps Assignment #02

## License
Educational purposes only

