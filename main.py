import os
import glob
import numpy as np
import nibabel as nib
import scipy.ndimage as ndi
from skimage import measure, morphology
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, LineString
import matplotlib.pyplot as plt
import pandas as pd


def read_image(filepath):
    img = nib.load(filepath)
    spacing = img.header.get_zooms()[:2]
    return np.squeeze(img.get_fdata()), spacing


def extract_lv_mask(image_data):
    lv_mask = (image_data == 1)
    lv_mask = ndi.binary_fill_holes(lv_mask)
    labeled = measure.label(lv_mask)
    if labeled.max() == 0: return None
    return (labeled == (np.argmax(np.bincount(labeled.flat)[1:]) + 1))


def extract_contour(lv_mask):
    contours = measure.find_contours(lv_mask, level=0.5)
    return max(contours, key=len)[:, ::-1] if contours else None


def get_landmarks(image_data, lv_mask, contour):
    la_mask = (image_data == 3)
    lv_boundary = lv_mask ^ morphology.binary_erosion(lv_mask)
    interface = lv_boundary & morphology.binary_dilation(la_mask, morphology.disk(3))
    coords = np.column_stack(np.where(interface))[:, ::-1]

    if len(coords) < 2:
        return None, None, None, None

    dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    idx1, idx2 = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)

    tree = cKDTree(contour)
    mv1_raw = contour[tree.query(coords[idx1])[1]]
    mv2_raw = contour[tree.query(coords[idx2])[1]]
    mid_m = (mv1_raw + mv2_raw) / 2.0
    distances = np.linalg.norm(contour - mid_m, axis=1)
    apex = contour[np.argmax(distances)]
    vec_la = apex - mid_m
    vec_mv = mv1_raw - mid_m
    
    cross_product = (vec_la[0] * vec_mv[1]) - (vec_la[1] * vec_mv[0])
    if cross_product < 0:
        mv1, mv2 = mv1_raw, mv2_raw
    else:
        mv1, mv2 = mv2_raw, mv1_raw
    return mv1, mv2, mid_m, apex


# gls
def get_ordered_myocardial_arc(contour, mv1, mv2, apex):
    tree = cKDTree(contour)
    i1 = tree.query(mv1)[1]
    i2 = tree.query(mv2)[1]
    ia = tree.query(apex)[1]
    n = len(contour)

    if i1 <= i2:
        path_fwd = list(range(i1, i2 + 1))
        path_bwd = list(range(i1, -1, -1)) + list(range(n - 1, i2 - 1, -1))
    else:
        path_fwd = list(range(i1, n)) + list(range(0, i2 + 1))
        path_bwd = list(range(i1, i2 - 1, -1))
    if ia in path_fwd:
        ordered_arc = contour[path_fwd]
    else:
        ordered_arc = contour[path_bwd]
    return ordered_arc


def resample_and_measure_arc(arc, spacing, num_points=200):
    arc_phys = arc * spacing
    diffs = np.diff(arc_phys, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    cum_dists = np.insert(np.cumsum(dists), 0, 0)
    total_length = cum_dists[-1]

    target_dists = np.linspace(0, total_length, num_points)
    x_interp = np.interp(target_dists, cum_dists, arc_phys[:, 0])
    y_interp = np.interp(target_dists, cum_dists, arc_phys[:, 1])
    resampled_arc = np.column_stack((x_interp, y_interp))
    return resampled_arc, total_length


def register_es_to_ed(ed_arc, es_arc, ed_mid, ed_apex, es_mid, es_apex, spacing):
    ed_mid_phys = ed_mid * spacing
    es_mid_phys = es_mid * spacing
    ed_shifted = ed_arc - ed_mid_phys
    es_shifted = es_arc - es_mid_phys

    vec_apex_ed = (ed_apex * spacing) - ed_mid_phys
    angle_apex_ed = np.arctan2(vec_apex_ed[1], vec_apex_ed[0])
    rot_ed = (np.pi / 2.0) - angle_apex_ed
    R_ed = np.array([[np.cos(rot_ed), -np.sin(rot_ed)], 
                     [np.sin(rot_ed),  np.cos(rot_ed)]])
    ed_aligned = np.dot(ed_shifted, R_ed.T)

    vec_mitral_ed = ed_aligned[-1] - ed_aligned[0]
    vec_mitral_es = es_shifted[-1] - es_shifted[0]
    angle_m_ed = np.arctan2(vec_mitral_ed[1], vec_mitral_ed[0])
    angle_m_es = np.arctan2(vec_mitral_es[1], vec_mitral_es[0])
    delta_angle = angle_m_ed - angle_m_es

    R_es = np.array([[np.cos(delta_angle), -np.sin(delta_angle)], 
                     [np.sin(delta_angle),  np.cos(delta_angle)]])
    es_aligned = np.dot(es_shifted, R_es.T)
    return ed_aligned, es_aligned

# simpson
def get_simpson_diameters(contour, apex, mid_m, spacing):
    long_axis_vec = mid_m - apex
    norm_vec = np.array([-long_axis_vec[1], long_axis_vec[0]], dtype=float)
    norm_length = np.linalg.norm(norm_vec)
    if norm_length > 0: 
        norm_vec = norm_vec / norm_length
        
    poly = Polygon(contour)
    diameters = []
    disk_lines = [] 

    for i in range(1, 21):
        P_i = apex + ((i - 0.5) / 20.0) * long_axis_vec
        line = LineString([P_i - 1000 * norm_vec, P_i + 1000 * norm_vec])
        inter = poly.intersection(line)
        if inter.geom_type == 'LineString' and not inter.is_empty:
            p1, p2 = np.array(inter.coords[0]), np.array(inter.coords[-1])
            d_phys = np.linalg.norm((p1 - p2) * spacing)
            diameters.append(d_phys)
            disk_lines.append((p1, p2))
        else:
            diameters.append(0.0)
            
    l_phys = np.linalg.norm(long_axis_vec * spacing)
    return np.array(diameters), l_phys, disk_lines



# processing and visualizing
def visualize_patient(data_store, p_id, results):
    views = ['2CH_ED', '2CH_ES', '4CH_ED', '4CH_ES']

    fig1, axes1 = plt.subplots(2, 2, figsize=(10, 10))
    fig1.canvas.manager.set_window_title(f'Anatomy & Simpson - {p_id}')
    axes1 = axes1.flatten()

    for idx, view in enumerate(views):
        ax = axes1[idx]
        if view not in data_store:
            ax.axis('off'); continue
            
        d = data_store[view]
        ax.imshow(d['img'], cmap='gray')
        ax.plot(d['cnt'][:,0], d['cnt'][:,1], 'g-', linewidth=2)
        m1, m2, mid, apex = d['landmarks']
        ax.plot([m1[0], m2[0]], [m1[1], m2[1]], 'r-o', markersize=6)
        ax.plot([mid[0], apex[0]], [mid[1], apex[1]], 'b--', linewidth=2)
        ax.scatter(apex[0], apex[1], c='yellow', s=100, zorder=5, edgecolors='k')
        
        for (p1, p2) in d['disks']: ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'c-', alpha=0.6)
        ax.set_title(view)
        ax.axis('off')
        
    plt.tight_layout()

    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 5))
    fig2.canvas.manager.set_window_title(f'GLS Deformation - {p_id}')

    for idx, plane in enumerate(['2CH', '4CH']):
        ax = axes2[idx]
        try:
            arc_ed = data_store[f'{plane}']['aligned_ed']
            arc_es = data_store[f'{plane}']['aligned_es']
            L_ed = data_store[f'{plane}']['C_ed']
            L_es = data_store[f'{plane}']['C_es']
            
            ax.plot(arc_ed[:,0], arc_ed[:,1], 'b-', linewidth=3, label=f'ED (L: {L_ed:.1f}mm)')
            ax.plot(arc_es[:,0], arc_es[:,1], 'r-', linewidth=3, label=f'ES (L: {L_es:.1f}mm)')
            
            ax.plot([arc_ed[0,0], arc_ed[-1,0]], [arc_ed[0,1], arc_ed[-1,1]], 'b--', alpha=0.3)
            ax.plot([arc_es[0,0], arc_es[-1,0]], [arc_es[0,1], arc_es[-1,1]], 'r--', alpha=0.3)
            
            strain = (L_es - L_ed) / L_ed * 100
            ax.set_title(f"{plane} Strain = {strain:.1f}%")
            ax.legend(loc='lower center')
            ax.invert_yaxis()
            ax.set_aspect('equal')
            ax.set_xlabel('mm')
            ax.set_ylabel('mm')
        except KeyError:
            ax.set_title(f"{plane} Missing")
            
    plt.tight_layout()
    plt.show()

def process_patient_biplane(patient_folder, show_plots=True):
    views = ['2CH_ED', '2CH_ES', '4CH_ED', '4CH_ES']
    raw_store = {}

    for view in views:
        fpath = glob.glob(os.path.join(patient_folder, f"*{view}_gt.nii.gz"))
        if not fpath: continue
        
        img, space = read_image(fpath[0])
        mask = extract_lv_mask(img)
        if mask is None: continue
        cnt = extract_contour(mask)
        if cnt is None: continue
        m1, m2, mid, apex = get_landmarks(img, mask, cnt)
        if m1 is None: continue
        
        raw_arc = get_ordered_myocardial_arc(cnt, m1, m2, apex)
        resampled_arc, c_len = resample_and_measure_arc(raw_arc, space, num_points=200)
        diams, length, disk_lines = get_simpson_diameters(cnt, apex, mid, space)
        
        raw_store[view] = {
            'img': img, 'cnt': cnt, 'landmarks': (m1, m2, mid, apex),
            'resampled_arc': resampled_arc, 'C': c_len, 'space': space,
            'disks': disk_lines, 'diams': diams, 'L': length
        }

    data_store = raw_store.copy()
    for plane in ['2CH', '4CH']:
        if f'{plane}_ED' in raw_store and f'{plane}_ES' in raw_store:
            ed_data = raw_store[f'{plane}_ED']
            es_data = raw_store[f'{plane}_ES']
            
            aligned_ed, aligned_es = register_es_to_ed(
                ed_data['resampled_arc'], es_data['resampled_arc'],
                ed_data['landmarks'][2], ed_data['landmarks'][3],
                es_data['landmarks'][2], es_data['landmarks'][3],
                ed_data['space']
            )
            
            data_store[f'{plane}'] = {
                'aligned_ed': aligned_ed,
                'aligned_es': aligned_es,
                'C_ed': ed_data['C'],
                'C_es': es_data['C']
            }

    try:
        ed_l = (data_store['2CH_ED']['L'] + data_store['4CH_ED']['L']) / 2
        edv = (np.pi / 4) * np.sum(data_store['2CH_ED']['diams'] * data_store['4CH_ED']['diams']) * (ed_l / 20) / 1000
        es_l = (data_store['2CH_ES']['L'] + data_store['4CH_ES']['L']) / 2
        esv = (np.pi / 4) * np.sum(data_store['2CH_ES']['diams'] * data_store['4CH_ES']['diams']) * (es_l / 20) / 1000
        ef = ((edv - esv) / edv) * 100
        
        gls_2ch = (data_store['2CH']['C_es'] - data_store['2CH']['C_ed']) / data_store['2CH']['C_ed'] * 100
        gls_4ch = (data_store['4CH']['C_es'] - data_store['4CH']['C_ed']) / data_store['4CH']['C_ed'] * 100
        gls_avg = (gls_2ch + gls_4ch) / 2
        
        results = {'EDV': edv, 'ESV': esv, 'EF': ef, 'GLS': gls_avg}
        if show_plots:
            visualize_patient(data_store, os.path.basename(patient_folder), results)
        return results
    except KeyError:
        return None


# plotting and csv
if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir,"database_nifti")
    main_path= os.path.join(current_dir,"camus_clinical_parameters_results.csv")
    
    patients_to_visualize = ['patient0286','patient0052','patient0075','patient0113', 'patient0445','patient0498','patient0023','patient0360','patient0021','patient0229'] 
   
    patient_dirs = sorted(glob.glob(os.path.join(dataset_path, "patient*")))
    all_results = []
    print("Processing started.")

    for p_dir in patient_dirs:
        p_id = os.path.basename(p_dir)
        print(f"Processing {p_id}...", end=" ")
        
        #show plot for selective patients
        show_this_plot = False
        if "all" in patients_to_visualize or p_id in patients_to_visualize:
            show_this_plot = True
            print("(Plotting enabled)", end=" ")
        results = process_patient_biplane(p_dir, show_plots=show_this_plot)
        if results is not None:
            results['Patient_ID'] = p_id
            all_results.append(results)
            print("Done.")
        else:
            print("Failed.")

    # CSV file saving
    if all_results:
        df = pd.DataFrame(all_results)
        cols = ['Patient_ID', 'EDV', 'ESV', 'EF', 'GLS']
        df = df[cols]
        csv_path = os.path.join(current_dir,"Cardiac_Analysis_Results.csv")
        df = df.round({'EDV': 2, 'ESV': 2, 'EF': 2, 'GLS': 2})
        df.to_csv(csv_path, index=False)
        print(f"\nSuccess. All results saved to: {csv_path}")
    else:
        print("\nNo valid data was processed.")