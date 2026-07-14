#!/usr/bin/env python3
"""
SmartAttendance Web Application
Flask-based web server for AI Attendance System
"""

from flask import Flask, render_template, request, jsonify, send_file
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
import json
import csv
from io import StringIO, BytesIO
import os

app = Flask(__name__)

# Configuration
DB_PATH = Path(__file__).parent / "attendance.db"
STUDENTS_DIR = Path(__file__).parent / "students"
REPORTS_DIR = Path(__file__).parent / "reports"

# ============================================================================
# DATABASE FUNCTIONS
# ============================================================================

def get_db_connection():
    """Get database connection"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            first_name TEXT NOT NULL,
            father_name TEXT NOT NULL,
            college TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            phone TEXT NOT NULL,
            registration_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'Active'
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            first_name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT NOT NULL,
            confidence_score REAL,
            UNIQUE(student_id, date)
        )
    ''')
    
    conn.commit()
    conn.close()

# ============================================================================
# ROUTES - PAGE ROUTES
# ============================================================================

@app.route('/')
def dashboard():
    """Dashboard page"""
    return render_template('index.html')

@app.route('/dashboard')
def dashboard_page():
    """Dashboard content"""
    return render_template('dashboard.html')

@app.route('/students')
def students_page():
    """Students page"""
    return render_template('students.html')

@app.route('/attendance')
def attendance_page():
    """Attendance page"""
    return render_template('attendance.html')

@app.route('/reports')
def reports_page():
    """Reports page"""
    return render_template('reports.html')

@app.route('/settings')
def settings_page():
    """Settings page"""
    return render_template('settings.html')

# ============================================================================
# API ROUTES - STUDENTS
# ============================================================================

@app.route('/api/students', methods=['GET'])
def get_students():
    """Get all students"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM students WHERE status = "Active" ORDER BY registration_date DESC')
        students = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return jsonify({'success': True, 'data': students})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/students/search', methods=['GET'])
def search_students():
    """Search students"""
    try:
        term = request.args.get('term', '').lower()
        conn = get_db_connection()
        cursor = conn.cursor()
        query = '%' + term + '%'
        cursor.execute('''
            SELECT * FROM students WHERE status = "Active" AND (
                LOWER(student_id) LIKE ? OR 
                LOWER(first_name) LIKE ? OR 
                LOWER(email) LIKE ?
            ) ORDER BY first_name
        ''', (query, query, query))
        students = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return jsonify({'success': True, 'data': students})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/students', methods=['POST'])
def add_student():
    """Add new student"""
    try:
        data = request.json
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO students (student_id, first_name, father_name, college, email, phone, status)
            VALUES (?, ?, ?, ?, ?, ?, 'Active')
        ''', (
            data['student_id'],
            data['first_name'],
            data['father_name'],
            data['college'],
            data['email'],
            data['phone']
        ))
        
        conn.commit()
        conn.close()
        return jsonify({'success': True, 'message': 'Student registered successfully'})
    except sqlite3.IntegrityError:
        return jsonify({'success': False, 'error': 'ID or Email already exists'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/students/<student_id>', methods=['GET'])
def get_student(student_id):
    """Get specific student"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM students WHERE student_id = ?', (student_id,))
        student = cursor.fetchone()
        conn.close()
        
        if student:
            return jsonify({'success': True, 'data': dict(student)})
        else:
            return jsonify({'success': False, 'error': 'Student not found'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ============================================================================
# API ROUTES - ATTENDANCE
# ============================================================================

@app.route('/api/attendance', methods=['POST'])
def mark_attendance():
    """Mark attendance"""
    try:
        data = request.json
        student_id = data['student_id']
        status = data['status']
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Get student name
        cursor.execute('SELECT first_name FROM students WHERE student_id = ?', (student_id,))
        student = cursor.fetchone()
        
        if not student:
            return jsonify({'success': False, 'error': 'Student not found'})
        
        today = datetime.now().strftime("%Y-%m-%d")
        time_str = datetime.now().strftime("%H:%M:%S")
        first_name = student['first_name']
        
        try:
            cursor.execute('''
                INSERT INTO attendance (student_id, first_name, date, time, status, confidence_score)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (student_id, first_name, today, time_str, status, 1.0))
            
            conn.commit()
            return jsonify({'success': True, 'message': f'{first_name} marked {status}'})
        except sqlite3.IntegrityError:
            return jsonify({'success': False, 'error': 'Already marked today'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})
    finally:
        conn.close()

@app.route('/api/attendance/today', methods=['GET'])
def get_today_attendance():
    """Get today's attendance"""
    try:
        today = datetime.now().strftime("%Y-%m-%d")
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT * FROM attendance WHERE date = ? ORDER BY first_name
        ''', (today,))
        records = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return jsonify({'success': True, 'data': records})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/attendance/all', methods=['GET'])
def get_all_attendance():
    """Get all attendance records"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM attendance ORDER BY date DESC, time DESC LIMIT 100')
        records = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return jsonify({'success': True, 'data': records})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ============================================================================
# API ROUTES - STATISTICS
# ============================================================================

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get attendance statistics"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Total students
        cursor.execute('SELECT COUNT(*) as count FROM students WHERE status = "Active"')
        total_students = cursor.fetchone()['count']
        
        # Today's attendance
        today = datetime.now().strftime("%Y-%m-%d")
        cursor.execute('SELECT COUNT(*) as count FROM attendance WHERE date = ? AND status = "Present"', (today,))
        today_present = cursor.fetchone()['count']
        
        cursor.execute('SELECT COUNT(*) as count FROM attendance WHERE date = ? AND status = "Absent"', (today,))
        today_absent = cursor.fetchone()['count']
        
        # Last 30 days
        start_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        cursor.execute('SELECT COUNT(*) as count FROM attendance WHERE date >= ? AND status = "Present"', (start_date,))
        total_present = cursor.fetchone()['count']
        
        cursor.execute('SELECT COUNT(*) as count FROM attendance WHERE date >= ? AND status = "Absent"', (start_date,))
        total_absent = cursor.fetchone()['count']
        
        conn.close()
        
        percentage = (total_present / (total_present + total_absent) * 100) if (total_present + total_absent) > 0 else 0
        
        return jsonify({
            'success': True,
            'data': {
                'total_students': total_students,
                'today_present': today_present,
                'today_absent': today_absent,
                'total_present': total_present,
                'total_absent': total_absent,
                'percentage': round(percentage, 2)
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ============================================================================
# API ROUTES - REPORTS
# ============================================================================

@app.route('/api/export/csv', methods=['GET'])
def export_csv():
    """Export attendance to CSV"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM attendance ORDER BY date DESC')
        records = cursor.fetchall()
        conn.close()
        
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(['ID', 'Student ID', 'Name', 'Date', 'Time', 'Status', 'Confidence'])
        
        for row in records:
            writer.writerow(row)
        
        output.seek(0)
        return send_file(
            BytesIO(output.getvalue().encode()),
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'attendance_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        )
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    """404 handler"""
    return jsonify({'success': False, 'error': 'Not found'}), 404

@app.errorhandler(500)
def server_error(error):
    """500 handler"""
    return jsonify({'success': False, 'error': 'Server error'}), 500

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    # Create directories
    STUDENTS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    
    # Initialize database
    init_db()
    
    # Run app
    print("\n" + "="*60)
    print("🌐 SmartAttendance Web Server")
    print("="*60)
    print("📍 URL: http://localhost:5000")
    print("🚀 Server starting...")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
