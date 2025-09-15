## MKSafeNet

This project comprises two main components: a Django web application (mksafenet) and a FastAPI application (cyber-bot). Each part serves different functionalities and can be run separately or together using Docker.

Before running the project, ensure you create an .env file inside the src directory with the following content for the Django application:

    DEBUG=True
    URL=127.0.0.1
    STATIC_ROOT=/static/
    MEDIA_ROOT=Media path here
    MEDIA_URL=/media/
    POSTGRES_DB=mksafenet
    POSTGRES_USER=postgres
    POSTGRES_PASSWORD=mksafenet
    POSTGRES_HOST=localhost
    POSTGRES_PORT=5432

You can change the actual values, or leave these in for development purposes.

### FastAPI specifics

The FastAPI application (**cyber-bot**) also requires a requirements.txt file for its dependencies. Ensure you manage and update this file separately if you are developing or modifying the FastAPI application.


## Run the project with Docker

Ensure Docker and Docker Compose are installed on your machine. Navigate to the root directory where the docker-compose.yaml file is located and run:

    docker-compose build
    docker-compose up

This will run the app with an empty database. To add an admin user,
while the containers are running, invoke:

    docker exec -it mksafenet_app python manage.py createsuperuser

## Run the Django project natively


Create and activate a virtual environment:

    python3 -m venv venv
    source venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

Set up the database: Ensure PostgreSQL is installed and running on your machine. If you haven’t already created a PostgreSQL user that matches the one specified in your .env file (default is **postgres**), create one. Create a database named **mksafenet** (or as specified in your .env file):

    createdb -U postgres mksafenet

Test the connection to make sure everything is configured correctly. If successful, you’ll be connected to the database.

    psql -U postgres -d mksafenet

Apply database migrations:

    python manage.py migrate

Create a superuser:

    python manage.py createsuperuser

Run the application:

    python manage.py runserver

## Run the FastAPI project natively

Navigate to the cyber-bot directory.

Ensure you have a separate virtual environment or activate the existing one:

    python -m venv venv
    source venv/bin/activate

Install FastAPI specific dependencies:

    pip install -r requirements.txt

Run the FastAPI server using Uvicorn:

    uvicorn main:app --reload

## Install pre-commit hooks

To ensure code quality and consistency, install pre-commit hooks by running:

    pre-commit install
