from flask import Flask, request, render_template, redirect, url_for, session
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
from PIL import Image
import io
from flask import Flask, request, render_template, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
import base64
import cv2



app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Used for session management
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'  # Database file
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)

# User model for the database
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

# Initialize the database (run this once to create the database)
#with app.app_context():
   # db.create_all()

# Load your trained model
model = tf.keras.models.load_model('model/glaucoma_detection_model.h5')

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/detect', methods=['GET', 'POST'])
def detect():
    if 'user_id' not in session:
        flash('Please log in to access this page.', 'warning')
        return redirect(url_for('login'))

    if request.method == 'POST':
        if 'image' not in request.files:
            return "No file uploaded", 400

        file = request.files['image']
        if file.filename == '':
            return "No file selected", 400

        try:
            # Convert the file to a file-like object
            image_bytes = io.BytesIO(file.read())

            # Load and preprocess the image
            img = load_img(image_bytes, target_size=(224, 224))  # Adjust size based on your model
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0
            
            # Make prediction
            prediction = model.predict(img_array)
            class_labels = ["Glaucoma", "Normal"]
            result = class_labels[1] if prediction[0][0] > 0.5 else class_labels[0]
            confidence = prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0]

            # Preprocessing steps
            processed_img = img_array[0] * 255  # Undo normalization for visualization

            # Pass result and image processing steps to the template
            return render_template('result.html', result=result, confidence=confidence, processed_img=processed_img.tolist())
        except Exception as e:
            return f"Error processing image: {e}", 500

    return render_template('detect.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        # Fetch the user from the database
        user = User.query.filter_by(username=username).first()

        if user and bcrypt.check_password_hash(user.password, password):
            session['user_id'] = user.id  # Store user ID in the session
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password.', 'danger')
            return redirect(url_for('login'))

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        # Check if the username already exists
        if User.query.filter_by(username=username).first():
            flash('Username already exists. Please choose a different one.', 'danger')
            return redirect(url_for('register'))

        # Hash the password before storing it
        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')

        # Save the new user
        new_user = User(username=username, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()

        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/remedy')
def remedy():
    if 'user_id' not in session:
        flash('Please log in to access this page.', 'warning')
        return redirect(url_for('login'))
    return render_template('remedy.html')

@app.route('/preprocess_page', methods=['GET', 'POST'])
def preprocess_page():
    if 'user_id' not in session:
        flash('Please log in to access this page.', 'warning')
        return redirect(url_for('login'))

    if request.method == 'POST':
        if 'file' not in request.files:
            return "No file uploaded", 400

        file = request.files['file']
        if file.filename == '':
            return "No file selected", 400

        # Read the uploaded image
        img_bytes = file.read()
        np_img = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        # Perform preprocessing and convert stages to Base64
        def to_base64(image):
            _, buffer = cv2.imencode('.jpg', image)
            return base64.b64encode(buffer).decode('utf-8')

        # Preprocessing stages
        original_base64 = to_base64(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_base64 = to_base64(gray)
        resized = cv2.resize(gray, (224, 224))
        resized_base64 = to_base64(resized)
        normalized = (resized / 255.0 * 255).astype(np.uint8)
        normalized_base64 = to_base64(normalized)

        # Send images to the template
        preprocessing_stages = {
            "original": original_base64,
            "gray": gray_base64,
            "resized": resized_base64,
            "normalized": normalized_base64
        }

        return render_template('preprocess.html', preprocessing_stages=preprocessing_stages)

    return render_template('preprocess.html')  # Initial page to upload image


@app.route('/logout')
def logout():
    session.pop('user_id', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))




if __name__ == '__main__':
    app.run(debug=True)
