FROM --platform=linux/amd64 pytorch/pytorch:2.6.0-cuda11.8-cudnn9-devel

# Ensures that Python output to stdout/stderr is not buffered: prevents missing information when terminating
ENV PYTHONUNBUFFERED=1

# Create a non-root user
RUN groupadd -r user && useradd -m --no-log-init -r -g user user

# Install git and other dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    unzip \
    wget \
    git-lfs \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /opt/app

# Copy requirements and install dependencies
COPY requirements.txt /opt/app/
RUN python -m pip install \
    --no-cache-dir \
    --no-color \
    --requirement /opt/app/requirements.txt

# Copy the simplified codebase
COPY processors /opt/app/processors
COPY inference /opt/app/inference
COPY config /opt/app/config
COPY main.py /opt/app/

# Change ownership to user after all operations
RUN chown -R user:user /opt/app

# Switch to user for runtime
USER user

# Set the entrypoint to run main.py
ENTRYPOINT ["python", "main.py"]
