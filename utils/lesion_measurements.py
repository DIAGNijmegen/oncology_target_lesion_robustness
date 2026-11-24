import os
import itertools
import pandas as pd
import numpy as np
import SimpleITK as sitk
from collections import Counter
from scipy.spatial.distance import pdist, squareform
from scipy.ndimage import binary_erosion, label

def calculate_angle_between_lines(point1, point2, point3, point4):
    # Convert points to vectors
    vector1 = np.array([point2[0] - point1[0], point2[1] - point1[1]])
    vector2 = np.array([point4[0] - point3[0], point4[1] - point3[1]])

    # Calculate the dot product of the vectors
    dot_product = np.dot(vector1, vector2)

    # Calculate the magnitudes of the vectors
    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    # Calculate the cosine of the angle between the vectors
    cos_angle = dot_product / (magnitude1 * magnitude2)

    # Ensure the cosine value is within valid range [-1, 1] for arccos
    cos_angle = np.clip(cos_angle, -1, 1)

    # Calculate the angle in radians
    angle = np.arccos(cos_angle)

    # Convert the angle to degrees
    angle_degrees = np.degrees(angle)

    return angle_degrees


def find_perpendicular_diameter(point1, point2, boundary_points):
    max_distance = 0
    short_axis_points = []

    # Get all pair combinations
    bp_combinations = list(itertools.combinations(boundary_points, 2))

    angle_dev = 0
    while len(short_axis_points) == 0:
        for point3, point4 in bp_combinations:
            angle = calculate_angle_between_lines(point1, point2, point3, point4)
            # Check if the angle of the line formed by p1 and p2 is close to perpendicular
            if abs(angle - 90) < angle_dev:
                distance = np.linalg.norm(point3 - point4)
                if distance > max_distance:
                    max_distance = distance
                    short_axis_points = [point3, point4]
        angle_dev += 1

    return max_distance, short_axis_points[0], short_axis_points[1]


def long_and_short_axis_diameters(mask):
    """
    Function to calculate the long- and short-axis diameters of a lesion from the segmentation mask.
    Using skimage.measure.regionprops is more optimized but doesn't guarantee that both measurements
    are perpendicular to each other.
    """
    longest_z, longest_z_bp = None, None
    long_axis_diameter, short_axis_diameter = 0, 0
    long_axis_points, short_axis_points = None, None
    for z, axial_slice in enumerate(mask):
        if np.amax(axial_slice) > 0:
            labeled_seg, num_features = label(axial_slice)
            if num_features > 1:
                # Remove all but largest component
                largest_component = Counter(x for x in labeled_seg.flatten() if x != 0).most_common(1)[0][0]
                labeled_seg[labeled_seg != largest_component] = 0
                labeled_seg[labeled_seg == largest_component] = 1

            # Perform erosion and subtract from the original to get boundary points
            eroded_shape = binary_erosion(labeled_seg)
            boundary_mask = labeled_seg - eroded_shape
            boundary_points = np.argwhere(boundary_mask == 1)

            # Compute all pairwise distances between boundary points
            distances = pdist(boundary_points, metric="euclidean")

            # Convert the distances to a square form
            distance_matrix = squareform(distances)

            # Find the maximum distance and the indices of the points forming the longest diameter
            long_diameter = np.max(distance_matrix)

            if long_diameter > long_axis_diameter:
                longest_z = z
                indices = np.unravel_index(
                    np.argmax(distance_matrix), distance_matrix.shape
                )
                point1, point2 = (
                    boundary_points[indices[0]],
                    boundary_points[indices[1]],
                )
                longest_z_bp = boundary_points

                long_axis_diameter = long_diameter
                long_axis_points = [np.append(point1, z), np.append(point2, z)]

    if longest_z != None:
        # Now get the longest perpendicular short axis
        short_diameter, point3, point4 = find_perpendicular_diameter(
            point1, point2, longest_z_bp
        )
        short_axis_diameter = short_diameter
        short_axis_points = [np.append(point3, longest_z), np.append(point4, longest_z)]

    return long_axis_diameter, short_axis_diameter, long_axis_points, short_axis_points


def read_and_calculate_diameters(mask_path, lesion_id):
    """
    Function to read in a mask and calculate the long- and short-axis diameters in physical space for a specific lesion_id.
    """
    # read in the mask
    mask_img = sitk.ReadImage(mask_path)
    mask_array = sitk.GetArrayFromImage(mask_img)

    # use the lesion_id column to find the specific lesion in the mask
    lesion_mask = mask_array == lesion_id
    spacing = mask_img.GetSpacing()

    # Out plane and in-plane calculations
    long_diam, short_diam, long_axis_points, short_axis_points = (
        long_and_short_axis_diameters(lesion_mask)
    )

    # Use spacing to convert voxel distances to physical mm
    # Convert voxel points [y, x, z] → physical coordinates [x, y, z]
    def phys(p):
        return np.array([p[1] * spacing[0], p[0] * spacing[1], p[2] * spacing[2]])

    long_pts_phys = [phys(p) for p in long_axis_points] if long_axis_points else None
    short_pts_phys = [phys(p) for p in short_axis_points] if short_axis_points else None

    # Compute physical distances
    long_mm = (
        np.linalg.norm(long_pts_phys[0] - long_pts_phys[1]) if long_axis_points else 0
    )
    short_mm = (
        np.linalg.norm(short_pts_phys[0] - short_pts_phys[1])
        if short_axis_points
        else 0
    )

    return long_mm, short_mm, long_axis_points, short_axis_points, spacing
