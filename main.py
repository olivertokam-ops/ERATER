import json
import os
import cv2
import time
import csv
import threading
from collections import defaultdict
from ultralytics import YOLO
from PIL import Image
import torch


class VisionThesisSystem:
    def __init__(self, config_path="config.json", output_csv="benchmark_metrics.csv"):
        # Caricamento configurazione esterna (nessuna soglia hardcoded)
        self.config = self._load_config(config_path)
        self.proximity_threshold = self.config.get("proximity_threshold_percent", 25.0)
        self.target_class = self.config.get("target_class", "person")

        # Inizializzazione Rilevatore Veloce
        print("[INIT] Caricamento YOLOv8...")
        self.detector = YOLO("yolov8n.pt")

        # Inizializzazione VLM (Slow Path)
        print("[INIT] Caricamento Vision-Language Model...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Fallback a Moondream se disponibile, altrimenti mock robusto integrato
        self.vlm_ready = False
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model_id = "vikhyatk/moondream2"
            revision = "2024-08-26"
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            self.vlm = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                revision=revision,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            ).to(self.device)
            self.vlm.eval()
            self.vlm_ready = True
            print(f"[INIT] VLM caricato con successo su {self.device.upper()}.")
        except Exception as e:
            print(f"[WARN] VLM locale non caricato ({e}). Attivata modalità euristica per test.")

        # Analytics di scena
        self.trajectories = defaultdict(list)
        self.first_seen = {}
        self.last_seen = {}  # Memorizza quando l'ID è stato visto l'ultima volta
        self.max_lost_seconds = self.config.get("max_lost_seconds", 3.0)
        self.latest_detected_labels = []

        # Concorrenza Thread-Safe
        self.vlm_busy = False
        self.latest_interpretation = "Premi 'C' per interpretazione semantica guidata dal contesto."

        # Telemetria & Logging
        self.output_csv = output_csv
        self._init_csv()

        # Journalisation des événements (Fonctionnalité 3)
        self.events_csv = self.config.get("events_csv", "events_log.csv")
        self.active_alerts = set()  # Ricorda chi ha già l'allerta attiva per non scrivere duplicati
        self._init_events_csv()

    def _load_config(self, config_path):
        if not os.path.exists(config_path):
            print(f"[WARN] File '{config_path}' non trovato. Uso parametri predefiniti.")
            return {}
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            print(f"[ERR] Errore di sintassi in '{config_path}': {e}. Uso parametri predefiniti.")
            return {}

    def _init_csv(self):
        with open(self.output_csv, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Frame_ID", "Timestamp", "FPS", "YOLO_Inference_ms", "Active_Objects_Count"])

    def _init_events_csv(self):
        with open(self.events_csv, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Track_ID", "Event_Type", "Alert_State", "Details"])

    def _log_event(self, track_id, event_type, alert_state, details=""):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.events_csv, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, track_id, event_type, alert_state, details])

    def _vlm_worker(self, frame_bgr, detected_summary):
        """Worker asincrono: analizza l'immagine senza bloccare il video."""
        try:
            rgb_img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_img)

            prompt = (
                f"In this scene, the real-time detector found: {detected_summary}. "
                "Briefly describe what the person is doing and their interaction with the environment."
            )

            if self.vlm_ready:
                image_embeds = self.vlm.encode_image(pil_img)
                response = self.vlm.answer_question(image_embeds, prompt, self.tokenizer)
            else:
                time.sleep(1.0)  # Simula latenza di inferenza VLM
                response = f"Analisi mock: Rilevati [{detected_summary}]. Persona posizionata nell'area di lavoro."

            self.latest_interpretation = response
        except Exception as err:
            self.latest_interpretation = f"Errore VLM: {str(err)}"
        finally:
            self.vlm_busy = False

    def trigger_vlm(self, frame):
        if not self.vlm_busy:
            self.vlm_busy = True
            self.latest_interpretation = "Elaborazione semantica in corso..."
            detected_summary = ", ".join(set(self.latest_detected_labels)) or "Nessun oggetto primario"
            t = threading.Thread(target=self._vlm_worker, args=(frame.copy(), detected_summary))
            t.daemon = True
            t.start()

    def process_analytics(self, frame, boxes, track_ids, class_ids, names):
        """Calcola coordinate, permanenza temporale, prossimità spaziale e salva gli eventi."""
        h, w, _ = frame.shape
        current_time = time.time()
        current_labels = []

        if track_ids is not None:
            for box, track_id, cls_id in zip(boxes, track_ids, class_ids):
                x1, y1, x2, y2 = map(int, box)
                label = names[int(cls_id)]
                current_labels.append(label)
                is_target_person = (label == self.target_class)

                # 1. Tracciamento centroide e traiettoria
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                self.trajectories[track_id].append((cx, cy))
                if len(self.trajectories[track_id]) > 20:
                    self.trajectories[track_id].pop(0)

                pts = self.trajectories[track_id]
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], (0, 255, 255), 2)

                # 2. Dwell Time & Evento APPARITION
                dwell_time = 0
                if is_target_person:
                    is_new = (track_id not in self.first_seen)
                    is_returned = (
                        track_id in self.last_seen
                        and (current_time - self.last_seen[track_id]) > self.max_lost_seconds
                    )

                    if is_new or is_returned:
                        self.first_seen[track_id] = current_time
                        self._log_event(track_id, "APPARITION", "NORMALE", "Persona rilevata nel campo visivo")

                    self.last_seen[track_id] = current_time
                    dwell_time = int(current_time - self.first_seen[track_id])

                # 3. Spatial Proximity & Eventi ALERTE_PROXIMITE / FIN_ALERTE
                box_area = (x2 - x1) * (y2 - y1)
                frame_area = w * h
                area_ratio = (box_area / frame_area) * 100

                if is_target_person and area_ratio > self.proximity_threshold:
                    proximity_alert = "VICINO"
                    color = (0, 0, 255)
                    if track_id not in self.active_alerts:
                        self.active_alerts.add(track_id)
                        self._log_event(track_id, "ALERTE_PROXIMITE", "VICINO", f"Area: {area_ratio:.1f}%")
                elif is_target_person:
                    proximity_alert = "NORMALE"
                    color = (0, 255, 0)
                    if track_id in self.active_alerts:
                        self.active_alerts.remove(track_id)
                        self._log_event(track_id, "FIN_ALERTE", "NORMALE", f"Area: {area_ratio:.1f}%")
                else:
                    proximity_alert = "OGGETTO"
                    color = (255, 165, 0)

                # 4. Render HUD sul singolo oggetto
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                if is_target_person:
                    hud_text = f"ID:{track_id} {label} ({dwell_time}s) [{proximity_alert}]"
                else:
                    hud_text = f"ID:{track_id} {label} [{proximity_alert}]"

                cv2.putText(frame, hud_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # 5. Evento PERTE_SUIVI (controlla se qualcuno è sparito da più di max_lost_seconds)
        lost_ids = [
            tid for tid, last_t in self.last_seen.items()
            if (current_time - last_t) > self.max_lost_seconds
        ]
        for tid in lost_ids:
            total_dwell = int(self.last_seen[tid] - self.first_seen.get(tid, self.last_seen[tid]))
            self._log_event(tid, "PERTE_SUIVI", "INACTIF", f"Durata totale: {total_dwell}s")
            del self.last_seen[tid]
            self.first_seen.pop(tid, None)
            self.active_alerts.discard(tid)

        return frame, current_labels

    def run(self):
        cam_idx = self.config.get("camera_index", 0)
        cap = cv2.VideoCapture(cam_idx)

        if not cap.isOpened():
            print(f"[ERRORE] Impossibile aprire la webcam (indice {cam_idx}). Verifica il collegamento.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.get("frame_width", 640))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.get("frame_height", 480))

        frame_count = 0
        prev_time = time.time()

        print("[START] Pipeline avviata. Premi 'C' per interrogare il VLM, 'Q' per terminare.")

        try:
            with open(self.output_csv, mode='a', newline='') as csv_file:
                csv_writer = csv.writer(csv_file)

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    start_infer = time.time()
                    # Tracking persistente con YOLOv8
                    results = self.detector.track(frame, persist=True, verbose=False)
                    yolo_latency_ms = (time.time() - start_infer) * 1000

                    r = results[0]
                    boxes = r.boxes.xyxy.cpu().numpy() if r.boxes.id is not None else None
                    track_ids = r.boxes.id.int().cpu().tolist() if r.boxes.id is not None else None
                    class_ids = r.boxes.cls.cpu().tolist() if r.boxes.id is not None else None

                    # Elaborazione analitica
                    annotated_frame, self.latest_detected_labels = self.process_analytics(
                        frame, boxes, track_ids, class_ids, r.names
                    )

                    # Calcolo FPS
                    curr_time = time.time()
                    fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
                    prev_time = curr_time
                    frame_count += 1

                    # Scrittura telemetria (campionata ogni 5 frame per efficienza)
                    if frame_count % 5 == 0:
                        active_count = len(track_ids) if track_ids else 0
                        csv_writer.writerow([
                            frame_count, round(curr_time, 2), round(fps, 1),
                            round(yolo_latency_ms, 2), active_count
                        ])

                    # Overlay Informazioni Superiori (Dashboard HUD)
                    cv2.rectangle(annotated_frame, (0, 0), (640, 45), (20, 20, 20), -1)
                    cv2.putText(
                        annotated_frame, f"FPS: {fps:.1f} | Latenza YOLO: {yolo_latency_ms:.1f}ms",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
                    )

                    vlm_status = "[VLM: Elaborazione...]" if self.vlm_busy else "[VLM: Pronto - Premi 'C']"
                    cv2.putText(
                        annotated_frame, vlm_status, (400, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1
                    )

                    # Overlay Risultato Semantico Inferiore
                    cv2.rectangle(annotated_frame, (0, 445), (640, 480), (10, 10, 10), -1)
                    cv2.putText(
                        annotated_frame, self.latest_interpretation[:80], (10, 468),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1
                    )

                    cv2.imshow("Sistema di Visione & Analytics Ambientale", annotated_frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('c'):
                        self.trigger_vlm(frame)
        except Exception as e:
            print(f"[ERRORE INATTESO] Interruzione durante l'esecuzione: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print(f"[FINISH] Risorse rilasciate. Metriche salvate in: {self.output_csv}")


if __name__ == "__main__":
    system = VisionThesisSystem()
    system.run()
