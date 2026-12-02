from ultralytics import YOLO

model = YOLO("veritaderm.pt")
print(model.names)

# apni_photo.jpg ki jagah image.png likho, kyunki tumhari photo ka yehi naam hai
results = model.predict("image.png", conf=0.25, save=True)
print("Ho gaya!")