
# Use an official Python runtime as a base image
FROM python:3.10-slim

# Prevents Python from writing .pyc files and enables unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set work directory
WORKDIR /app

# Add Portainer team label
LABEL io.portainer.accesscontrol.teams="skillab-all"

# Install system dependencies
RUN apt-get update && apt-get install -y gcc

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose the port FastAPI will run on
EXPOSE 8000

# Start FastAPI server
CMD ["uvicorn", "Demand_Forecasting:app", "--host", "0.0.0.0", "--port", "8000"]
