import cv2
import numpy as np

def evaluate_fitness(threshold, histogram, total_pixels):
    """Calculates Otsu's between-class variance for a given threshold (fitness to maximize)."""
    t = int(np.clip(threshold, 0, 255))
    
    # Background (pixels < threshold)
    weight_bg = np.sum(histogram[:t]) / total_pixels
    if weight_bg == 0 or weight_bg == 1.0:
        return 0
        
    mean_bg = np.sum(np.arange(t) * histogram[:t]) / (weight_bg * total_pixels)
    
    # Foreground (pixels >= threshold)
    weight_fg = 1.0 - weight_bg
    mean_fg = np.sum(np.arange(t, 256) * histogram[t:]) / (weight_fg * total_pixels)
    
    # Return between-class variance
    return weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

def pso_image_segmentation(image_path, num_particles=30, max_iter=50):
    # 1. Read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image not found. Please provide a valid path.")
        
    # Calculate histogram once for efficiency
    hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
    total_pixels = img.shape[0] * img.shape[1]
    
    # 2. PSO Parameters
    w = 0.7  # Inertia
    c1 = 1.5 # Cognitive (pull toward personal best)
    c2 = 1.5 # Social (pull toward global best)
    
    # 3. Initialize swarm (positions are pixel values 0-255)
    particles = np.random.uniform(0, 255, num_particles)
    velocities = np.random.uniform(-10, 10, num_particles)
    pbest_positions = particles.copy()
    pbest_scores = np.zeros(num_particles)
    
    gbest_position = 0
    gbest_score = -1
    
    # 4. Initial fitness evaluation
    for i in range(num_particles):
        score = evaluate_fitness(particles[i], hist, total_pixels)
        pbest_scores[i] = score
        if score > gbest_score:
            gbest_score = score
            gbest_position = particles[i]
            
    # 5. Optimization Loop
    for iteration in range(max_iter):
        for i in range(num_particles):
            r1, r2 = np.random.rand(2)
            
            # Update velocity and position
            velocities[i] = (w * velocities[i] + 
                             c1 * r1 * (pbest_positions[i] - particles[i]) + 
                             c2 * r2 * (gbest_position - particles[i]))
            
            particles[i] += velocities[i]
            particles[i] = np.clip(particles[i], 0, 255) # Lock within valid pixel bounds
            
            # Evaluate new position
            score = evaluate_fitness(particles[i], hist, total_pixels)
            
            # Update Personal and Global Bests
            if score > pbest_scores[i]:
                pbest_scores[i] = score
                pbest_positions[i] = particles[i]
                
            if score > gbest_score:
                gbest_score = score
                gbest_position = particles[i]
                
    # 6. Apply the optimal threshold to binarize the image
    optimal_threshold = int(gbest_position)
    _, segmented_img = cv2.threshold(img, optimal_threshold, 255, cv2.THRESH_BINARY)
    
    return img, segmented_img, optimal_threshold

# ==========================================
# Execution Example
# ==========================================
if __name__ == "__main__":
    # Replace with your local image file
    original, segmented, optimal_t = pso_image_segmentation('dohiphoto.jpg')
    print(f"PSO Optimization Complete.")
    print(f"Optimal Image Threshold Found: {optimal_t}")
    print("5. Opening image windows...")
    
    # ADD THESE TWO LINES: This tells OpenCV to make the windows resizable
    cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Segmented", cv2.WINDOW_NORMAL)
    
    # Now display the images in those resizable windows
    cv2.imshow("Original", original)
    cv2.imshow("Segmented", segmented)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("6. Program finished and closed.")
    
    
    
    pass