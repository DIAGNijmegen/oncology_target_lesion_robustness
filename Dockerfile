FROM python:3.14-slim

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy repository files into the container
COPY . .

ENV PYTHONPATH=/app
ENV MPLBACKEND=Agg

# Start with an interactive shell by default.
# To run Jupyter in the container, override the command or use docker run ... jupyter notebook
CMD ["bash"]
