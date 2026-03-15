import os

from web_api.app_factory import initialize_app

# Initialize the Flask app with all endpoints and dependencies
app = initialize_app()

if __name__ == '__main__':
    # Allow overriding the port via environment variable (defaults to 5055)
    port = int(os.getenv('FLASK_PORT', '5055'))
    app.run(debug=True, host='0.0.0.0', port=port, use_reloader = False)


