
from face_engine import FaceEngine
from face_database import FaceDatabase

def main():
    print("\nInitializing FaceGuard AI...")

    engine = FaceEngine()
    database = FaceDatabase()

    print("[SUCCESS] YuNet face detector loaded.")
    print("[SUCCESS] SFace recognition model loaded.")
    print("[SUCCESS] Face database initialized.")

    print("\nRegistered people:", database.get_people())
    print("\nFaceGuard AI engine is ready!")

if __name__ == "__main__":
    main()
