import cv2
import face_recognition
import os
import sqlite3
import pandas as pd
from datetime import datetime
import numpy as np
import logging
from pathlib import Path
import config

# Setup Logging
if config.ENABLE_LOGGING:
    logging.basicConfig(
        filename=config.LOG_FILE,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
else:
    logging.basicConfig(level=logging.WARNING)

logger = logging.getLogger(__name__)

class AttendanceSystem:
    def __init__(self):
        """Initialize the AI Attendance System"""
        self.db_path = config.DB_NAME
        self.students_dir = config.STUDENTS_FOLDER
        self.known_encodings = []
        self.known_names = []
        self.known_ids = []
        self.recognized_today = set()
        self.stats = {
            'total_faces_detected': 0,
            'total_recognized': 0,
            'total_unknown': 0,
            'frames_processed': 0
        }
        
        self._setup_database()
        self._load_known_faces()
    
    def _setup_database(self):
        """Setup SQLite database with enhanced schema"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create students table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS students(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE,
            name TEXT NOT NULL,
            email TEXT,
            phone TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        
        # Create attendance table with enhanced fields
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT,
            student_name TEXT,
            date TEXT,
            entry_time TEXT,
            exit_time TEXT,
            confidence_score REAL,
            status TEXT DEFAULT 'Present',
            FOREIGN KEY(student_id) REFERENCES students(student_id)
        )
        """)
        
        # Create face encodings table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS face_encodings(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT,
            encoding BLOB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(student_id) REFERENCES students(student_id)
        )
        """)
        
        conn.commit()
        conn.close()
        logger.info("Database setup completed")
    
    def _load_known_faces(self):
        """Load and encode known faces from students folder"""
        print("\n" + "="*60)
        print("Loading Known Faces...")
        print("="*60)
        
        os.makedirs(self.students_dir, exist_ok=True)
        image_files = sorted([f for f in os.listdir(self.students_dir) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        
        if not image_files:
            print("⚠ WARNING: No student images found in 'students' folder")
            print("Please add student photos named as: FirstName.jpg")
            return
        
        for idx, file in enumerate(image_files, 1):
            try:
                img_path = os.path.join(self.students_dir, file)
                img = cv2.imread(img_path)
                
                if img is None:
                    print(f"✗ Failed to load: {file}")
                    continue
                
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(rgb, model=config.RECOGNITION_MODEL)
                
                if len(encodings) == 0:
                    print(f"✗ No face found in: {file}")
                    continue
                
                if len(encodings) > 1:
                    print(f"⚠ Multiple faces in {file}, using first face")
                
                student_name = os.path.splitext(file)[0]
                self.known_encodings.append(encodings[0])
                self.known_names.append(student_name)
                self.known_ids.append(student_name.lower())
                
                print(f"✓ [{idx}] Loaded: {student_name}")
                logger.info(f"Loaded face encoding for: {student_name}")
                
            except Exception as e:
                print(f"✗ Error processing {file}: {str(e)}")
                logger.error(f"Error loading {file}: {str(e)}")
        
        print(f"\n✓ Total faces loaded: {len(self.known_names)}")
        if self.known_names:
            print(f"✓ Students: {', '.join(self.known_names)}")
        print("="*60 + "\n")
    
    def mark_attendance(self, name, confidence):
        """Mark attendance with confidence score"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            today = datetime.now().strftime("%Y-%m-%d")
            current_time = datetime.now().strftime("%H:%M:%S")
            
            # Check if already marked today
            cursor.execute("""
            SELECT id FROM attendance 
            WHERE student_name=? AND date=?
            """, (name, today))
            
            result = cursor.fetchone()
            
            if result is None:
                cursor.execute("""
                INSERT INTO attendance(student_name, student_id, date, entry_time, 
                                     confidence_score, status)
                VALUES(?, ?, ?, ?, ?, 'Present')
                """, (name, name.lower(), today, current_time, confidence))
                
                conn.commit()
                self.recognized_today.add(name)
                print(f"✓ {name} marked present at {current_time} (Confidence: {confidence:.2%})")
                logger.info(f"Attendance marked for {name} - Confidence: {confidence:.2%}")
            else:
                print(f"ℹ {name} already marked present today")
            
            conn.close()
            
        except Exception as e:
            print(f"✗ Error marking attendance for {name}: {str(e)}")
            logger.error(f"Error marking attendance: {str(e)}")
    
    def process_frame(self, frame):
        """Process a single frame for face detection and recognition"""
        self.stats['frames_processed'] += 1
        
        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=config.FRAME_RESIZE_FACTOR, 
                                 fy=config.FRAME_RESIZE_FACTOR)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        face_locations = face_recognition.face_locations(rgb_small, model=config.RECOGNITION_MODEL)
        self.stats['total_faces_detected'] += len(face_locations)
        
        if len(face_locations) == 0:
            return frame, []
        
        # Get encodings for detected faces
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)
        
        results = []
        
        for face_encoding, face_location in zip(face_encodings, face_locations):
            
            if len(self.known_encodings) == 0:
                # No known faces loaded
                results.append({
                    'name': 'UNKNOWN',
                    'confidence': 0.0,
                    'location': face_location,
                    'color': config.UNKNOWN_BOX_COLOR
                })
                self.stats['total_unknown'] += 1
                continue
            
            # Compare faces
            distances = face_recognition.face_distance(self.known_encodings, face_encoding)
            best_match_idx = np.argmin(distances)
            best_distance = distances[best_match_idx]
            
            # Calculate confidence (inverse of distance)
            confidence = 1 - best_distance
            
            if confidence >= config.CONFIDENCE_THRESHOLD:
                name = self.known_names[best_match_idx]
                self.stats['total_recognized'] += 1
                
                # Mark attendance
                if name not in self.recognized_today:
                    self.mark_attendance(name, confidence)
                
                color = config.BOX_COLOR
                
                results.append({
                    'name': name,
                    'confidence': confidence,
                    'location': face_location,
                    'color': color
                })
            else:
                self.stats['total_unknown'] += 1
                results.append({
                    'name': 'UNKNOWN',
                    'confidence': confidence,
                    'location': face_location,
                    'color': config.UNKNOWN_BOX_COLOR
                })
        
        # Draw results on frame
        frame = self._draw_results(frame, results)
        
        return frame, results
    
    def _draw_results(self, frame, results):
        """Draw detection and recognition results on frame"""
        h, w = frame.shape[:2]
        
        for result in results:
            name = result['name']
            confidence = result['confidence']
            face_location = result['location']
            color = result['color']
            
            # Scale coordinates back to original frame size
            top, right, bottom, left = face_location
            top = int(top / config.FRAME_RESIZE_FACTOR)
            right = int(right / config.FRAME_RESIZE_FACTOR)
            bottom = int(bottom / config.FRAME_RESIZE_FACTOR)
            left = int(left / config.FRAME_RESIZE_FACTOR)
            
            # Draw face box
            if config.SHOW_FACE_BOXES:
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Prepare label
            if name == 'UNKNOWN':
                label = f"UNKNOWN ({confidence:.0%})"
            else:
                label = f"{name} ({confidence:.0%})" if config.DISPLAY_CONFIDENCE else name
            
            # Draw label background
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 
                                                   config.FONT_SIZE, 2)
            cv2.rectangle(frame, (left, bottom - label_size[1] - baseline),
                         (left + label_size[0], bottom), color, cv2.FILLED)
            
            # Draw label text
            cv2.putText(frame, label, (left, bottom - baseline),
                       cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SIZE,
                       (255, 255, 255), 2)
        
        return frame
    
    def display_stats(self, frame):
        """Display real-time statistics on frame"""
        y_offset = 30
        
        stats_text = [
            f"Frames: {self.stats['frames_processed']}",
            f"Detected: {self.stats['total_faces_detected']}",
            f"Recognized: {self.stats['total_recognized']}",
            f"Unknown: {self.stats['total_unknown']}",
            f"Marked Today: {len(self.recognized_today)}"
        ]
        
        for text in stats_text:
            cv2.putText(frame, text, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_offset += 25
        
        return frame
    
    def run(self):
        """Run the main attendance system"""
        print("\n" + "="*60)
        print("AI-Based Attendance Monitoring System")
        print("="*60)
        print("Press 'q' to quit")
        print("Press 'e' to export report")
        print("Press 'c' to clear today's records")
        print("="*60 + "\n")
        
        if len(self.known_encodings) == 0:
            print("✗ ERROR: No student faces loaded!")
            print("Please add student photos to the 'students' folder")
            logger.error("No student faces loaded - system cannot start")
            return
        
        camera = cv2.VideoCapture(config.CAMERA_INDEX)
        
        if not camera.isOpened():
            print("✗ ERROR: Could not open webcam!")
            logger.error("Failed to open webcam")
            return
        
        frame_count = 0
        
        try:
            while True:
                success, frame = camera.read()
                
                if not success or frame is None:
                    print("✗ Failed to read from webcam")
                    break
                
                frame_count += 1
                
                # Skip frames for faster processing
                if frame_count % config.FRAME_SKIP_RATE == 0:
                    frame, results = self.process_frame(frame)
                
                # Display statistics
                frame = self.display_stats(frame)
                
                # Show current time
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cv2.putText(frame, current_time, (frame.shape[1] - 250, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow("AI Attendance System", frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n✓ Exiting system...")
                    break
                elif key == ord('e'):
                    self.export_report()
                elif key == ord('c'):
                    self.recognized_today.clear()
                    print("✓ Today's records cleared")
                    logger.info("Today's records cleared")
        
        except KeyboardInterrupt:
            print("\n✓ System interrupted by user")
            logger.info("System interrupted")
        finally:
            camera.release()
            cv2.destroyAllWindows()
            
            if config.AUTO_EXPORT_ON_EXIT:
                self.export_report()
            
            logger.info("System shutdown completed")
            print("✓ System shutdown completed\n")
    
    def export_report(self, report_type="daily"):
        """Export attendance report"""
        try:
            os.makedirs(config.REPORT_FOLDER, exist_ok=True)
            
            conn = sqlite3.connect(self.db_path)
            df = pd.read_sql_query("SELECT * FROM attendance", conn)
            conn.close()
            
            if df.empty:
                print("ℹ No attendance records to export")
                return
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = os.path.join(config.REPORT_FOLDER, 
                                      f"attendance_report_{timestamp}.csv")
            
            df.to_csv(report_path, index=False)
            print(f"\n✓ Report exported: {report_path}")
            print(f"✓ Total records: {len(df)}")
            
            logger.info(f"Report exported: {report_path}")
            
        except Exception as e:
            print(f"✗ Error exporting report: {str(e)}")
            logger.error(f"Error exporting report: {str(e)}")

def main():
    """Main entry point"""
    try:
        system = AttendanceSystem()
        system.run()
    except Exception as e:
        print(f"✗ Fatal error: {str(e)}")
        logger.critical(f"Fatal error: {str(e)}")

if __name__ == "__main__":
    main()