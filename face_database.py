
import json
import numpy as np
from pathlib import Path


class FaceDatabase:

    def __init__(self):
        self.database_dir = Path(__file__).resolve().parent / "database"
        self.database_dir.mkdir(exist_ok=True)

        self.database_file = self.database_dir / "face_embeddings.json"
        self.records = self.load_database()

    def load_database(self):
        if not self.database_file.exists():
            return []

        try:
            with open(self.database_file, "r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, list):
                return []

            clean_records = []

            for record in data:
                if not isinstance(record, dict):
                    continue

                name = str(record.get("name", "")).strip()
                embedding = np.asarray(
                    record.get("embedding", []),
                    dtype=np.float32
                ).flatten()

                if not name or embedding.shape != (128,):
                    continue

                if not np.all(np.isfinite(embedding)):
                    continue

                # Remove exact duplicate embeddings for the same person.
                duplicate = False

                for existing in clean_records:
                    if existing["name"].casefold() != name.casefold():
                        continue

                    old = np.asarray(
                        existing["embedding"], dtype=np.float32
                    )

                    denominator = np.linalg.norm(embedding) * np.linalg.norm(old)

                    if denominator > 0:
                        similarity = float(
                            np.dot(embedding, old) / denominator
                        )

                        if similarity >= 0.99999:
                            duplicate = True
                            break

                if not duplicate:
                    clean_records.append({
                        "name": name,
                        "embedding": embedding.tolist()
                    })

            # Persist cleaned records.
            if len(clean_records) != len(data):
                self.records = clean_records
                self.save_database()

            return clean_records

        except (json.JSONDecodeError, OSError, ValueError, TypeError):
            return []

    def save_database(self):
        temp_file = self.database_file.with_suffix(".tmp")

        with open(temp_file, "w", encoding="utf-8") as file:
            json.dump(self.records, file, indent=4)

        temp_file.replace(self.database_file)

    def add_face(self, name, embedding):
        name = name.strip()

        if not name:
            raise ValueError("Person name cannot be empty.")

        embedding = np.asarray(
            embedding, dtype=np.float32
        ).flatten()

        if embedding.shape != (128,):
            raise ValueError("Invalid face embedding. Expected 128 features.")

        if not np.all(np.isfinite(embedding)):
            raise ValueError("Face embedding contains invalid values.")

        # Prevent saving the same face image twice for the same person.
        for record in self.records:
            if record["name"].casefold() != name.casefold():
                continue

            old = np.asarray(record["embedding"], dtype=np.float32)
            denominator = np.linalg.norm(embedding) * np.linalg.norm(old)

            if denominator > 0:
                similarity = float(np.dot(embedding, old) / denominator)

                if similarity >= 0.99999:
                    return False

        self.records.append({
            "name": name,
            "embedding": embedding.tolist()
        })

        self.save_database()
        return True

    def find_match(self, embedding, engine, threshold=0.363):
        best_name = "Unknown"
        best_score = -1.0

        for record in self.records:
            stored_embedding = record.get("embedding")

            if not stored_embedding:
                continue

            score = engine.cosine_similarity(
                embedding, stored_embedding
            )

            if score > best_score:
                best_score = score
                best_name = record["name"]

        if best_score >= threshold:
            return best_name, best_score

        return "Unknown", best_score

    def get_people(self):
        return sorted(set(record["name"] for record in self.records))

    def clear_database(self):
        self.records = []
        self.save_database()
