FROM python:3.12-slim-bookworm

WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project files
COPY . .

# Expose the Flask port
EXPOSE 5000

# Set environment variables so the app binds to all interfaces suitable for Docker
ENV FLASK_HOST=0.0.0.0
ENV FLASK_PORT=5000

# Run the Flask application
CMD ["python", "web/app.py"]
