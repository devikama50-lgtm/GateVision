# 🚗 GateVision – AI-Powered Vehicle Recognition & Service Gate Management System

## 📌 Project Overview

**GateVision** is an AI-powered vehicle recognition and service gate management system designed to automate vehicle identification and appointment verification at automobile service centers.

The system uses **YOLO (You Only Look Once)** for vehicle number plate detection and **PaddleOCR** for extracting registration numbers from detected plates.

By integrating computer vision, Optical Character Recognition (OCR), and appointment database matching, GateVision helps service centers identify arriving vehicles, verify scheduled appointments, and notify the assigned service advisors.

The application provides a Streamlit-based interface that allows service personnel to monitor vehicle arrivals through a live webcam feed and view the corresponding appointment information.

## 🎯 Problem Statement

Traditional vehicle entry and appointment verification at service centers often involve manual registration number checking, appointment searching, and staff coordination.

This process can lead to:
- Delays during vehicle entry.
- Manual errors in registration number identification.
- Difficulty locating appointment information.
- Delayed communication between gate staff and service advisors.

GateVision addresses these challenges by automating vehicle number plate recognition and appointment verification.

## ✨ Key Features

### 1. Live Vehicle Detection
- Captures vehicle footage through a webcam.
- Uses a custom-trained YOLO model to detect vehicle number plates.
- Identifies number plate regions from the camera feed.

### 2. Automatic Number Plate Recognition
- Uses PaddleOCR to extract text from detected number plates.
- Processes extracted text to improve recognition.
- Normalizes registration numbers into a consistent format for matching.

### 3. Appointment Verification
- Matches the recognized vehicle registration number against the appointment records.
- Retrieves relevant customer and vehicle information.
- Displays appointment details when a matching record is found.

### 4. Customer and Vehicle Information
For matched appointments, the application displays available information such as:
- Customer name.
- Vehicle registration number.
- Vehicle model.
- Appointment time.
- Assigned service advisor.
- Service type.
- Service reason.

### 5. Walk-in Vehicle Handling
- Identifies vehicles that do not have a matching appointment.
- Displays a notification indicating that the vehicle is a new walk-in.
- Supports handling vehicles without scheduled appointments.

### 6. Service Advisor Assignment
- Assigns service advisors based on their availability.
- Supports a maximum of two appointment slots per advisor.
- Checks advisor availability before assigning a new appointment.
- Displays an appropriate message when no advisors are available.

### 7. Staff Notification Management
- Records vehicle arrival notifications.
- Maintains notification information for service staff.
- Supports advisor communication through the notification module.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | User interface |
| YOLO | Number plate detection |
| PaddleOCR | Number plate text recognition |
| OpenCV | Webcam access and image processing |
| Pandas | Appointment and staff data handling |
| CSV | Local appointment and staff record storage |
| Git & GitHub | Version control and project hosting |

## 🏗️ System Architecture

GateVision follows a modular architecture consisting of a user interface and a vehicle recognition and processing service.

**Main components:**

1. **Streamlit Application (`app.py`)**
   - Provides the application interface.
   - Handles webcam input and user interactions.
   - Displays detection results, appointment details, and staff information.

2. **Vehicle Processing Service (`gatevision_service.py`)**
   - Processes webcam frames.
   - Performs number plate detection using YOLO.
   - Extracts registration numbers using PaddleOCR.
   - Cleans and normalizes recognized text.
   - Matches registration numbers against appointment records.
   - Handles advisor assignment and arrival notification logging.

3. **Advisor Notification Module (`advisor_notifications.py`)**
   - Supports service advisor notification functionality.
   - Manages advisor-related notification operations.

## 🔄 Application Workflow

The application follows this sequence:

```text
        Live Webcam Feed
               |
               v
       Frame Processing
               |
               v
      YOLO Plate Detection
               |
               v
        Plate Extraction
               |
               v
          PaddleOCR
               |
               v
     Text Normalization
               |
               v
     Appointment Matching
               |
         +-----+-----+
         |           |
         v           v
    Match Found   No Match
         |           |
         v           v
 Appointment     Walk-in
  Details       Registration
         |
         v
   Advisor Availability
         |
         v
   Advisor Assignment
         |
         v
   Arrival Notification
```

## 📂 Project Structure

```text
GateVision/
│
├── app.py
│
├── gatevision_service.py
│
├── advisor_notifications.py
│
├── requirements.txt
│
├── README.md
│
├── .gitignore
│
├── models/                  # Local YOLO model weights
│   └── best (4).pt
│
├── booking_details.csv      # Appointment records
│
├── staff_details.csv        # Service advisor records
│
└── gate_notifications.csv   # Generated arrival notifications
```

**Note:** The model weights, CSV data files, virtual environments, and sensitive configuration files are excluded from the GitHub repository. They must be configured locally before running the application.

### step 4: Configure Local Data Files

Create the required appointment and staff CSV files.

**booking_details.csv**

Required columns:

- registration_number
- customer_name
- vehicle_model
- appointment_time
- service_advisor
- service_type
- service_reason

**staff_details.csv**

Required columns:

- employee_id
- employee_name
- designation
- specialization
- phone_number
- notification
- notification_time
- notification_status

The application should be provided with the appropriate local records before testing.

### Step 5: Run the Application

Start GateVision using:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

## 📊 Expected Output

When a vehicle enters the service gate:

**For vehicles with existing appointments:**
- The vehicle number plate is detected.
- The registration number is extracted.
- The corresponding appointment is identified.
- Customer and vehicle details are displayed.
- An available service advisor is assigned.
- An arrival notification is recorded.

**For vehicles without appointments:**
- The registration number is extracted.
- The application identifies the vehicle as a walk-in.
- An appropriate walk-in message is displayed.

## 🔮 Future Enhancements

Potential improvements include:

- Integration with a centralized service management database.
- Real-time WhatsApp and email notifications for service advisors.
- Improved recognition accuracy under different lighting and weather conditions.
- Cloud-based deployment.
- Advanced appointment scheduling and service advisor management.
- Integration with dealership management systems.

## 💡 Project Highlights

- Applied computer vision to solve a real-world automobile service management problem.
- Integrated YOLO object detection with PaddleOCR.
- Developed an automated vehicle identification and appointment matching workflow.
- Implemented advisor availability and assignment logic.
- Built a user-friendly application using Streamlit.
- Organized the application into modular Python components.

## 👩‍💻 Author

**Devika M A**

GitHub: [@devikama50-lgtm](https://github.com/devikama50-lgtm)

**Project:** GateVision – AI-Powered Vehicle Recognition & Service Gate Management System

---

*GateVision demonstrates how Artificial Intelligence and Computer Vision can be applied to automate vehicle identification and improve service center operations.*
