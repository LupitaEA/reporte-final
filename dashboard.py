import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# 1. MÉTRICAS Y DATOS DEL MODELO
accuracy  = 0.97
precision = 0.99
recall    = 0.97
f1        = 0.98
auc_val   = 0.99

# Matriz de confusión
conf_matrix = np.array([[188, 27],
                        [48, 1919]])

# FPR y TPR 
fpr = np.array([
    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0., 0.00930233, 0.00930233, 0.00930233,
    0.00930233, 0.01395349, 0.01395349, 0.01860465, 0.01860465,
    0.02325581, 0.02325581, 0.02325581, 0.02325581, 0.02790698,
    0.02790698, 0.0372093, 0.0372093, 0.04186047, 0.04186047,
    0.04186047, 0.04186047, 0.04186047, 0.04186047, 0.04186047,
    0.04186047, 0.04651163, 0.04651163, 0.05116279, 0.05116279,
    0.05581395, 0.05581395, 0.06046512, 0.06046512, 0.06511628,
    0.06511628, 0.06511628, 0.06976744, 0.06976744, 0.0744186,
    0.0744186, 0.07906977, 0.07906977, 0.08837209, 0.08837209,
    0.09767442, 0.09767442, 0.10232558, 0.10232558, 0.10697674,
    0.10697674, 0.11162791, 0.11162791, 0.11627907, 0.11627907,
    0.1255814, 0.1255814, 0.13023256, 0.13023256, 0.13488372,
    0.13488372, 0.13953488, 0.13953488, 0.15813953, 0.15813953,
    0.1627907, 0.1627907, 0.16744186, 0.16744186, 0.18139535,
    0.18139535, 0.18604651, 0.18604651, 0.22790698, 0.22790698,
    0.2372093, 0.2372093, 0.2372093, 0.24651163, 0.24651163,
    0.25581395, 0.25581395, 0.26511628, 0.26511628, 0.2744186,
    0.2744186, 0.27906977, 0.27906977, 0.28372093, 0.28372093,
    0.28837209, 0.28837209, 0.30697674, 0.30697674, 0.33953488,
    0.33953488, 0.34418605, 0.34418605, 0.35813953, 0.35813953,
    0.37209302, 0.37209302, 0.4, 0.4, 0.45581395, 0.45581395,
    0.64186047, 0.64186047, 0.64651163, 0.64651163, 0.71162791,
    0.71162791, 0.72093023, 0.72093023, 0.73953488, 0.73953488,
    0.91162791, 0.92093023, 0.93023256, 0.93023256, 1.
])

tpr = np.array([
    0., 0.05541434, 0.06964921, 0.08032537, 0.08795119, 0.09354347,
    0.09710219, 0.09913574, 0.10320285, 0.10371124, 0.1052364,
    0.10625318, 0.10676157, 0.10828673, 0.11032028, 0.11133706,
    0.11235384, 0.113879, 0.11591256, 0.11794611, 0.1184545,
    0.12048805, 0.12150483, 0.12455516, 0.12557194, 0.1270971,
    0.12913066, 0.13116421, 0.13218099, 0.13268937, 0.13370615,
    0.13472293, 0.13573971, 0.13726487, 0.13828165, 0.1403152,
    0.14133198, 0.14743264, 0.14844942, 0.15200813, 0.15302491,
    0.15658363, 0.15861718, 0.16268429, 0.16370107, 0.17285206,
    0.17386884, 0.17488561, 0.17590239, 0.19572954, 0.19674631,
    0.2236909, 0.22470768, 0.24656838, 0.24758516, 0.24961871,
    0.25063549, 0.25470259, 0.25571937, 0.26639553, 0.2674123,
    0.27147941, 0.27249619, 0.29994916, 0.30096594, 0.33604474,
    0.33706151, 0.37061515, 0.37163193, 0.41179461, 0.41281139,
    0.4168785, 0.41789527, 0.42806304, 0.42907982, 0.46009151,
    0.46110829, 0.48500254, 0.48601932, 0.4911032, 0.49211998,
    0.50940519, 0.51042196, 0.51652262, 0.5175394, 0.52923233,
    0.53024911, 0.5394001, 0.54041688, 0.54600915, 0.54702593,
    0.54956787, 0.55058465, 0.55210981, 0.55363498, 0.57803762,
    0.5790544, 0.59989832, 0.6009151, 0.60599898, 0.60701576,
    0.61565836, 0.61667514, 0.6227758, 0.62379258, 0.63396035,
    0.63497712, 0.63955262, 0.6405694, 0.65022877, 0.65124555,
    0.65683782, 0.6578546, 0.6664972, 0.66751398, 0.69903406,
    0.70005084, 0.71835282, 0.7193696, 0.72140315, 0.72241993,
    0.72292832, 0.72394509, 0.74072191, 0.74173869, 0.75749873,
    0.75851551, 0.76664972, 0.7676665, 0.7808846, 0.78190137,
    0.81545501, 0.81647178, 0.83223183, 0.83223183, 0.83426538,
    0.83528216, 0.83934926, 0.83934926, 0.84595831, 0.84595831,
    0.85460092, 0.85460092, 0.85815963, 0.85917641, 0.8901881,
    0.8901881, 0.89679715, 0.89679715, 0.90899847, 0.90899847,
    0.91357397, 0.91459075, 0.9166243, 0.91764108, 0.9252669,
    0.92628368, 0.94814438, 0.94814438, 0.95221149, 0.95221149,
    0.95475343, 0.95475343, 0.95780376, 0.95780376, 0.95932893,
    0.95932893, 0.9603457, 0.96390442, 0.96390442, 0.9649212,
    0.9649212, 0.96593798, 0.96593798, 0.96898831, 0.96898831,
    0.97000508, 0.97000508, 0.97102186, 0.97102186, 0.97254703,
    0.97254703, 0.97407219, 0.97407219, 0.97458058, 0.97458058,
    0.97508897, 0.97508897, 0.97610574, 0.97610574, 0.97661413,
    0.97661413, 0.97864769, 0.97864769, 0.98068124, 0.98068124,
    0.98118963, 0.98118963, 0.98169802, 0.98169802, 0.98271479,
    0.98271479, 0.98423996, 0.98423996, 0.98474835, 0.98474835,
    0.98576512, 0.98576512, 0.98627351, 0.98729029, 0.98729029,
    0.98779868, 0.98779868, 0.98830707, 0.98830707, 0.99034062,
    0.99034062, 0.9913574, 0.9913574, 0.99237417, 0.99237417,
    0.99288256, 0.99288256, 0.99339095, 0.99339095, 0.99389934,
    0.99389934, 0.99440773, 0.99440773, 0.99491612, 0.99491612,
    0.9954245, 0.9954245, 0.99593289, 0.99593289, 0.99644128,
    0.99644128, 0.99694967, 0.99694967, 0.99745806, 0.99745806,
    0.99796645, 0.99796645, 0.99847483, 0.99847483, 0.99898322,
    0.99898322, 0.99949161, 0.99949161, 0.99949161, 0.99949161,
    1., 1.])

# Igualar longitudes por seguridad
min_len = min(len(fpr), len(tpr))
fpr = fpr[:min_len]
tpr = tpr[:min_len]
roc_auc = auc_val

# 2. CARGA DEL DATASET PARA LOS GRÁFICOS EXPLORATORIOS
df = pd.read_csv("datos_sin_outliers.csv")

col_genero = "Género"
col_tiempo = "Promedio_tiempo_pantalla"
col_ubic   = "Urbano_o_Rural"
col_rec    = "Recomendación_excedida"
col_edad   = "Edad"
col_disp   = "Dispositivo_principal"

# 3. CREAR DASHBOARD
def create_dashboard():
    root = tk.Tk()
    root.title("Dashboard de Predicción de Exceso de Tiempo en Pantallaa")
    root.geometry("1000x600")

    # Notebook con pestañas
    notebook = ttk.Notebook(root)
    tab_modelo = ttk.Frame(notebook)
    tab_plots  = ttk.Frame(notebook)
    notebook.add(tab_modelo, text="Modelo")
    notebook.add(tab_plots,  text="Visualizaciones")
    notebook.pack(fill="both", expand=True)

    # PESTAÑA 1: MODELO
    tab_modelo.rowconfigure(1, weight=1)
    tab_modelo.rowconfigure(2, weight=1)
    tab_modelo.columnconfigure(0, weight=1)
    tab_modelo.columnconfigure(1, weight=1)

    lbl_title = ttk.Label(
        tab_modelo, text="Métricas del Modelo",
        font=("Helvetica", 16, "bold")
    )
    lbl_title.grid(row=0, column=0, columnspan=2, pady=10)

    metrics_frame = ttk.Frame(tab_modelo, padding=10)
    metrics_frame.grid(row=1, column=0, sticky="nw", padx=10, pady=10)

    ttk.Label(metrics_frame, text=f"Accuracy:  {accuracy:.2f}").grid(row=0, column=0, sticky="w")
    ttk.Label(metrics_frame, text=f"Precision: {precision:.2f}").grid(row=1, column=0, sticky="w")
    ttk.Label(metrics_frame, text=f"Recall:    {recall:.2f}").grid(row=2, column=0, sticky="w")
    ttk.Label(metrics_frame, text=f"F1-Score:  {f1:.2f}").grid(row=3, column=0, sticky="w")
    ttk.Label(metrics_frame, text=f"AUC ROC:   {roc_auc:.2f}").grid(row=4, column=0, sticky="w", pady=(0, 10))

    def mostrar_detalles():
        msg = (
            "Modelo de Regresión Logística\n\n"
            f"Accuracy:  {accuracy:.2f}\n"
            f"Precision: {precision:.2f}\n"
            f"Recall:    {recall:.2f}\n"
            f"F1-Score:  {f1:.2f}\n"
            f"AUC ROC:   {roc_auc:.2f}"
        )
        messagebox.showinfo("Detalles del modelo", msg)

    def salir():
        root.destroy()

    btn_frame = ttk.Frame(metrics_frame)
    btn_frame.grid(row=5, column=0, pady=5, sticky="w")
    ttk.Button(btn_frame, text="Mostrar detalles", command=mostrar_detalles).pack(side="left", padx=5)
    ttk.Button(btn_frame, text="Salir", command=salir).pack(side="left", padx=5)

    # Heatmap matriz de confusión (derecha-arriba)
    heat_frame = ttk.LabelFrame(tab_modelo, text="Matriz de Confusión (Heatmap)")
    heat_frame.grid(row=1, column=1, sticky="nsew", padx=10, pady=10)

    fig_heat = Figure(figsize=(.5, .2), dpi=100)
    ax_heat = fig_heat.add_subplot(111)

    cax = ax_heat.imshow(conf_matrix, interpolation='nearest', cmap="Blues")
    fig_heat.colorbar(cax, ax=ax_heat, shrink=0.8)

    ax_heat.set_title("Matriz de Confusión", fontsize=8)
    ax_heat.set_xlabel("Predicción", fontsize=6)
    ax_heat.set_ylabel("Valor real", fontsize=6)

    class_names = ["No Excede", "Excede"]
    ax_heat.set_xticks([0, 1])
    ax_heat.set_yticks([0, 1])
    ax_heat.set_xticklabels(class_names)
    ax_heat.set_yticklabels(class_names)

    # Textos dentro de las celdas
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            ax_heat.text(
                j, i, conf_matrix[i, j],
                ha="center", va="center",
                color="white" if conf_matrix[i, j] > conf_matrix.max() / 2 else "black"
            )

    canvas_heat = FigureCanvasTkAgg(fig_heat, master=heat_frame)
    canvas_heat.draw()
    canvas_heat.get_tk_widget().pack(fill="both", expand=True)

    # Curva ROC (fila abajo, a todo lo ancho)
    roc_frame = ttk.LabelFrame(tab_modelo, text="Curva ROC")
    roc_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=10, pady=10)

    fig_roc = Figure(figsize=(3, 0.5), dpi=100)
    ax_roc = fig_roc.add_subplot(111)

    ax_roc.plot(fpr, tpr, color="#EB984E", linewidth=2, label=f"AUC = {roc_auc:.2f}")
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1)

    ax_roc.set_xlabel("Tasa de falsos " \
    "positivos (FPR)", fontsize=8)
    ax_roc.set_ylabel("Tasa de verdaderos" \
    " positivos (TPR)", fontsize=8)
    ax_roc.set_title("Curva ROC", fontsize=10)
    ax_roc.legend(loc="lower right")

    canvas_roc = FigureCanvasTkAgg(fig_roc, master=roc_frame)
    canvas_roc.draw()
    canvas_roc.get_tk_widget().pack(fill="both", expand=True)

    # PESTAÑA 2: VISUALIZACIONES
    tab_plots.rowconfigure(0, weight=1)
    tab_plots.rowconfigure(1, weight=1)
    tab_plots.columnconfigure(0, weight=1)
    tab_plots.columnconfigure(1, weight=1)

    # Boxplot Género vs Tiempo (arriba-izquierda) 
    box_genero_frame = ttk.LabelFrame(tab_plots, text="Boxplot: Género vs Promedio de tiempo en pantalla")
    box_genero_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

    fig_box_gen = Figure(figsize=(3.5, 2.5), dpi=100)
    ax_box_gen = fig_box_gen.add_subplot(111)

    gen_group = df.groupby(col_genero)[col_tiempo]
    gen_labels = list(gen_group.groups.keys())
    gen_data   = [gen_group.get_group(g).values for g in gen_labels]

    box = ax_box_gen.boxplot(
        gen_data,
        labels=gen_labels,
        patch_artist=True
    )

    colors = ["#5DADE2", "#F5B041", "#AF7AC5"]  
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax_box_gen.set_title("Distribución del tiempo en pantalla por género")
    ax_box_gen.set_ylabel("Promedio de tiempo en pantalla")

    canvas_box_gen = FigureCanvasTkAgg(fig_box_gen, master=box_genero_frame)
    canvas_box_gen.draw()
    canvas_box_gen.get_tk_widget().pack(fill="both", expand=True)

    # Violin Ubicación vs Tiempo (arriba-derecha) 
    viol_urb_frame = ttk.LabelFrame(tab_plots, text="Violinplot: Ubicación vs Promedio de tiempo en pantalla")
    viol_urb_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)

    fig_viol_urb = Figure(figsize=(3.5, 2.5), dpi=100)
    ax_viol_urb = fig_viol_urb.add_subplot(111)

    ubic_group  = df.groupby(col_ubic)[col_tiempo]
    ubic_labels = list(ubic_group.groups.keys())
    ubic_data   = [ubic_group.get_group(u).values for u in ubic_labels]

    if ubic_data:
        positions = np.arange(1, len(ubic_labels) + 1)
        parts = ax_viol_urb.violinplot(
            ubic_data,
            positions=positions,
            showmeans=True,
            showmedians=True
        )
        
        for pc in parts['bodies']:
            pc.set_facecolor("#58D68D")
            pc.set_edgecolor("black")
            pc.set_alpha(0.8)

        ax_viol_urb.set_xticks(positions)
        ax_viol_urb.set_xticklabels(ubic_labels)

    ax_viol_urb.set_title("Distribución del tiempo en pantalla por ubicación")
    ax_viol_urb.set_ylabel("Promedio de tiempo en pantalla")

    canvas_viol_urb = FigureCanvasTkAgg(fig_viol_urb, master=viol_urb_frame)
    canvas_viol_urb.draw()
    canvas_viol_urb.get_tk_widget().pack(fill="both", expand=True)

    # Boxplot Recomendación vs Edad (abajo-izquierda)
    box_edad_frame = ttk.LabelFrame(tab_plots, text="Boxplot: Recomendación excedida vs Edad")
    box_edad_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)

    fig_box_edad = Figure(figsize=(3.5, 2.5), dpi=100)
    ax_box_edad = fig_box_edad.add_subplot(111)

    rec_group  = df.groupby(col_rec)[col_edad]
    rec_labels = list(rec_group.groups.keys())
    rec_data   = [rec_group.get_group(r).values for r in rec_labels]

    box2 = ax_box_edad.boxplot(
        rec_data,
        labels=rec_labels,
        patch_artist=True
    )
    colors2 = ["#85C1E9", "#EC7063"]
    for patch, color in zip(box2['boxes'], colors2):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax_box_edad.set_title("Distribución de la edad según recomendación excedida")
    ax_box_edad.set_ylabel("Edad")

    canvas_box_edad = FigureCanvasTkAgg(fig_box_edad, master=box_edad_frame)
    canvas_box_edad.draw()
    canvas_box_edad.get_tk_widget().pack(fill="both", expand=True)

    # Violin Dispositivo vs Tiempo (abajo-derecha) 
    viol_disp_frame = ttk.LabelFrame(tab_plots, text="Violinplot: Dispositivo principal vs Promedio de tiempo en pantalla")
    viol_disp_frame.grid(row=1, column=1, sticky="nsew", padx=10, pady=10)

    fig_viol_disp = Figure(figsize=(3.5, 2.5), dpi=100)
    ax_viol_disp = fig_viol_disp.add_subplot(111)

    disp_group  = df.groupby(col_disp)[col_tiempo]
    disp_labels = list(disp_group.groups.keys())
    disp_data   = [disp_group.get_group(d).values for d in disp_labels]

    if disp_data:
        positions = np.arange(1, len(disp_labels) + 1)
        parts2 = ax_viol_disp.violinplot(
            disp_data,
            positions=positions,
            showmeans=True,
            showmedians=True
        )
        for pc in parts2['bodies']:
            pc.set_facecolor("#AF7AC5")
            pc.set_edgecolor("black")
            pc.set_alpha(0.85)

        ax_viol_disp.set_xticks(positions)
        ax_viol_disp.set_xticklabels(disp_labels)

    ax_viol_disp.set_title("Distribución del tiempo en pantalla por dispositivo principal")
    ax_viol_disp.set_ylabel("Promedio de tiempo en pantalla")

    canvas_viol_disp = FigureCanvasTkAgg(fig_viol_disp, master=viol_disp_frame)
    canvas_viol_disp.draw()
    canvas_viol_disp.get_tk_widget().pack(fill="both", expand=True)


    root.mainloop()


if __name__ == "__main__":
    create_dashboard()

