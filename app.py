def process_video(filepath, camera_id="cam1"):
    sess = Session()
    cap = cv2.VideoCapture(filepath)
    frame_no = 0
    last_plate = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_no += 1

            vehicles = detector.detect_vehicles(frame)

            for (vx1,vy1,vx2,vy2) in vehicles:
                vehicle_crop = frame[vy1:vy2, vx1:vx2]
                if vehicle_crop.size == 0:
                    continue

                plates = detector.detect_plates(vehicle_crop)

                for (px1,py1,px2,py2) in plates:
                    plate_crop = vehicle_crop[py1:py2, px1:px2]
                    plate_text = read_plate(plate_crop)

                    if not plate_text or len(plate_text) <6:
                        continue

                    last_plate = plate_text.strip()

                    location_name = CAMERA_LOCATIONS.get(camera_id, "Unknown Location")

                    sess.execute(
                        events.insert().values(
                            object_id="vehicle",
                            object_type="vehicle",
                            plate=last_plate,
                            camera_id=camera_id,
                            location=location_name,
                            timestamp=datetime.utcnow(),
                            frame=frame_no,
                            x=float(vx1), y=float(vy1),
                            w=float(vx2-vx1), h=float(vy2-vy1)
                        )
                    )

            sess.commit()

    finally:
        cap.release()
        sess.close()
        processing.pop(filepath, None)
