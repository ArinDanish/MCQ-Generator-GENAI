# Use the AWS Lambda Python base image
FROM public.ecr.aws/lambda/python:3.11

#Install system dependencies needed for faiss-cpu
RUN yum -y install \
  gcc \
  gcc-c++ \
  make \
  cmake \
  libgcc \
  libgomp \
  && yum clean all

#Copy requirements.txt first (for caching layer)
COPY requirements.txt .

#Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

#Copy your Lambda handler code
COPY lambda_handler.py .

#Command for Lambda
CMD ["lambda_handler.lambda_handler"]
# Use official lightweight Python image
# FROM python:3.11-slim

# # Set environment variables
# ENV PYTHONDONTWRITEBYTECODE=1
# ENV PYTHONUNBUFFERED=1

# # Set work directory
# WORKDIR /app

# # Install system dependencies (FAISS requires BLAS + g++)
# RUN apt-get update && apt-get install -y \
#     build-essential \
#     libopenblas-dev \
#     libomp-dev \
#     && rm -rf /var/lib/apt/lists/*

# # Copy requirements file (we’ll create it)
# COPY requirements.txt .

# # Install Python dependencies
# RUN pip install --no-cache-dir -r requirements.txt

# # Copy the project files
# COPY . .

# # Run the script by default
# CMD ["python", "llm_unitsV2.py"]


