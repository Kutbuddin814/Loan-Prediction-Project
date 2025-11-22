# Use a lightweight Python base image (Python 3.9)
FROM python:3.9-slim

# Set the working directory inside the container
WORKDIR /app

# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the saved model file and the API script
COPY loan_predictor_rf_model.joblib . 
COPY app.py .

# Expose the port that Flask will run on (5000)
EXPOSE 5000

# Command to run the Flask application when the container starts
CMD ["python", "app.py"]