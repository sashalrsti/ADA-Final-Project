import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from typing import List, Tuple, Dict

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Sales Order Optimizer",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CUSTOM CSS
# =============================================================================

st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    
    /* Sidebar - Dark professional */
    [data-testid="stSidebar"] {
        background-color: #0f1419;
    }
    
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    [data-testid="stSidebar"] .stRadio > label {
        color: #ffffff !important;
        font-weight: 500;
    }
    
    [data-testid="stSidebar"] .stSlider > label {
        color: #ffffff !important;
        font-weight: 500;
    }
    
    [data-testid="stSidebar"] .stCheckbox > label {
        color: #ffffff !important;
    }
    
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
    }
    
    [data-testid="stSidebar"] hr {
        border-color: #2d3741;
    }
    
    /* Slider styling - minimal */
    [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] > div {
        background-color: transparent !important;
    }
    
    [data-testid="stSidebar"] .stSlider span {
        color: #ffffff !important;
    }
    
    /* Metric cards - Teal theme */
    [data-testid="stMetric"] {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1a8d8d;
    }
    
    [data-testid="stMetric"] label {
        color: #495057 !important;
        font-size: 0.9rem;
    }
    
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #1a8d8d !important;
        font-weight: 700;
    }
    
    /* Headers */
    h1 {
        color: #1a1a2e;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    h2, h3 {
        color: #2d3436;
        font-weight: 600;
    }
    
    /* Buttons - Teal */
    .stButton > button {
        background-color: #1a8d8d;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.5rem 2rem;
        font-weight: 600;
    }
    
    .stButton > button:hover {
        background-color: #147a7a;
    }
    
    /* Tables */
    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab"] {
        color: #495057;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        color: #1a8d8d !important;
        border-bottom-color: #1a8d8d !important;
    }
    
    /* Info/Success boxes */
    .stAlert {
        border-radius: 8px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        font-weight: 600;
        color: #2d3436;
    }
    
    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Radio buttons in sidebar */
    [data-testid="stSidebar"] .stRadio > div {
        gap: 0.5rem;
    }
    
    [data-testid="stSidebar"] .stRadio > div > label {
        padding: 0.5rem 1rem;
        border-radius: 6px;
        transition: background-color 0.2s;
    }
    
    [data-testid="stSidebar"] .stRadio > div > label:hover {
        background-color: #1a2634;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# ALGORITHMS
# =============================================================================

def greedy_knapsack(items: List[Tuple[int, int, str]], capacity: int) -> Dict:
    """Greedy algorithm based on profit density."""
    start_time = time.time() #to calculate the execution time, this is the start time

    items_with_density = [] #store each items together with its profit per weight
    for i, (weight, value, item_id) in enumerate(items): #for every order in items, get its weight, value, and ID
        if weight > 0: #ignore if quantity is 0
            density = value / weight #how much profit is gotten per 1 unit of capacity
            items_with_density.append((density, weight, value, item_id, i)) #store item with density
    
    items_with_density.sort(key=lambda x: x[0], reverse=True) #sort item by density in descending order so the item with the highest profit per unit comes first
    
    #to prepare result containers
    selected_items = []
    total_weight = 0
    total_profit = 0
    
    for density, weight, value, item_id, idx in items_with_density: #start selecting items from best to worst
        if total_weight + weight <= capacity: #capacity check
            selected_items.append((item_id, weight, value)) #adding the items to update the chosen orders, used space, and total profit
            total_weight += weight
            total_profit += value
    
    exec_time = time.time() - start_time #measure execution time
    
    return {
        'algorithm': 'Greedy',
        'selected_items': selected_items,
        'total_profit': total_profit,
        'total_weight': total_weight,
        'capacity': capacity,
        'utilization': (total_weight / capacity) * 100 if capacity > 0 else 0,
        'exec_time': exec_time,
        'items_selected': len(selected_items)
    }


def dp_knapsack(items: List[Tuple[int, int, str]], capacity: int) -> Dict:
    """Dynamic Programming Algorithm for 0/1 Knapsack."""
    start_time = time.time()
    
    n = len(items) #stores how many orders we're working with
    dp = [[0 for _ in range(capacity + 1)] for _ in range(n + 1)] #creates a 2d table
    
    for i in range(1, n + 1): #process items one by one
        weight, value, _ = items[i - 1] #get current item
        for w in range(capacity + 1): #loop through capacities, test all possible capacities from 0 to current capacity
            dp[i][w] = dp[i - 1][w] #do not take item if the best profit is same as before
            if weight <= w:
                dp[i][w] = max(dp[i][w], dp[i - 1][w - weight] + value) #take the item if the item fits and is the bigger one


    selected_items = []
    total_weight = 0
    w = capacity
    
    for i in range(n, 0, -1): #backtracking, start from the last item and go backwards
        if dp[i][w] != dp[i - 1][w]: #check if item was used
            weight, value, item_id = items[i - 1] #store the item
            selected_items.append((item_id, weight, value))
            total_weight += weight
            w -= weight
    
    exec_time = time.time() - start_time
    
    return {
        'algorithm': 'Dynamic Programming',
        'selected_items': selected_items,
        'total_profit': dp[n][capacity],
        'total_weight': total_weight,
        'capacity': capacity,
        'utilization': (total_weight / capacity) * 100 if capacity > 0 else 0,
        'exec_time': exec_time,
        'items_selected': len(selected_items)
    }


def bruteforce_knapsack(items: List[Tuple[int, int, str]], capacity: int) -> Dict:
    """Brute Force Algorithm (Exhaustive Search)."""
    start_time = time.time()
    
    n = len(items)
    #keeps best solution so far
    best_profit = 0
    best_subset = []
    best_weight = 0
    
    for mask in range(1 << n): #loop over all possibilities
        #reset current selection
        current_weight = 0
        current_profit = 0
        current_subset = []
        
        for i in range(n): #check whether item i is included
            if mask & (1 << i):
                weight, value, item_id = items[i] #if order i is selected then we add this order to the current group
                current_weight += weight
                current_profit += value
                current_subset.append((item_id, weight, value))
        
        if current_weight <= capacity and current_profit > best_profit: #check if its better than what we had
            best_profit = current_profit
            best_subset = current_subset
            best_weight = current_weight
    
    exec_time = time.time() - start_time
    
    return {
        'algorithm': 'Brute Force',
        'selected_items': best_subset,
        'total_profit': best_profit,
        'total_weight': best_weight,
        'capacity': capacity,
        'utilization': (best_weight / capacity) * 100 if capacity > 0 else 0,
        'exec_time': exec_time,
        'items_selected': len(best_subset)
    }

# =============================================================================
# LOAD DATA
# =============================================================================

@st.cache_data #if this function has already run before, don’t run it again, just reuse the result
def load_data():
    """Load dan preprocess dataset Superstore."""
    try: #open csv file
        df = pd.read_csv('Sample - Superstore.csv', encoding='latin-1')
    except:
        df = pd.read_csv('Sample - Superstore.csv', encoding='utf-8') #data is stored in df
    
    df_orders = df[['Order ID', 'Quantity', 'Profit']].copy() #only keep the columns needed
    df_aggregated = df_orders.groupby('Order ID').agg({ #groups rows by order id because each order can appear many times in the csv
        'Quantity': 'sum',
        'Profit': 'sum'
    }).reset_index()
    
    df_filtered = df_aggregated[ #removes orders that lose money and have 0 quantity
        (df_aggregated['Profit'] > 0) & 
        (df_aggregated['Quantity'] > 0)
    ].copy()
    
    df_filtered['Quantity'] = df_filtered['Quantity'].astype(int)
    df_filtered['Profit'] = df_filtered['Profit'].round().astype(int)
    df_filtered = df_filtered.reset_index(drop=True) #clean up row numbers
    
    return df, df_filtered


def create_items(df: pd.DataFrame, n_samples: int, seed: int = 42) -> List[Tuple[int, int, str]]: #picks random orders from the dataset and turn them into knapsack items
    """Create a list of items for the knapsack of the dataframe."""
    np.random.seed(seed)
    sample_df = df.sample(n=min(n_samples, len(df)), random_state=seed)
    
    items = [] #store all knapsack items
    for _, row in sample_df.iterrows(): #loops through every selected order
        items.append((
            int(row['Quantity']),
            int(row['Profit']),
            row['Order ID']
        ))
    
    return items

# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================

with st.sidebar:
    st.markdown("## Sales Order Optimizer")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        ["Dashboard", "Data Explorer", "Run Optimization", "Analysis Results", "About"],
        label_visibility="visible"
    )
    
    st.markdown("---")
    st.markdown("### Settings")
    
    dataset_size = st.slider("Dataset Size", 10, 100, 50, 5)
    capacity = st.slider("Capacity", 50, 500, 200, 25)
    
    st.markdown("---")
    st.markdown("### Algorithm")
    run_greedy = st.checkbox("Greedy", value=True)
    run_dp = st.checkbox("Dynamic Programming", value=True)
    run_bf = st.checkbox("Brute Force", value=dataset_size <= 20)
    
    if dataset_size > 20 and run_bf:
        st.warning("Brute Force is slow for n > 20")

# =============================================================================
# LOAD DATA
# =============================================================================

df_raw, df_processed = load_data()
items = create_items(df_processed, dataset_size)

# Color palette - Teal/Blue professional
COLORS = ['#1a8d8d', '#2ecc71', '#3498db']

# =============================================================================
# DASHBOARD
# =============================================================================

if page == "Dashboard":
    st.title("Sales Order Optimization")
    st.markdown("Comparison of algorithms for maximizing profit in order selection.")
    
    results = []
    
    if run_greedy:
        results.append(greedy_knapsack(items, capacity))
    if run_dp:
        results.append(dp_knapsack(items, capacity))
    if run_bf and dataset_size <= 20:
        results.append(bruteforce_knapsack(items, capacity))
    
    st.markdown("### Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Orders", f"{len(df_processed):,}")
    
    with col2:
        st.metric("Sample Size", f"{dataset_size}")
    
    with col3:
        st.metric("Capacity", f"{capacity}")
    
    with col4:
        if results:
            best = max(results, key=lambda x: x['total_profit'])
            st.metric("Best Profit", f"${best['total_profit']:,}")
    
    st.markdown("---")
    
    if results:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Profit Comparison")
            
            fig = go.Figure()
            
            for i, r in enumerate(results):
                fig.add_trace(go.Bar(
                    x=[r['algorithm']],
                    y=[r['total_profit']],
                    name=r['algorithm'],
                    marker_color=COLORS[i % len(COLORS)],
                    text=[f"${r['total_profit']:,}"],
                    textposition='outside',
                    textfont=dict(size=14, color='#2d3436')
                ))
            
            fig.update_layout(
                showlegend=False,
                height=400,
                yaxis_title="Total Profit ($)",
                xaxis_title="",
                plot_bgcolor='#ffffff',
                paper_bgcolor='#ffffff',
                font=dict(color='#2d3436'),
                yaxis=dict(gridcolor='#e9ecef'),
                margin=dict(t=40)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Execution Time")
            
            fig = go.Figure()
            
            for i, r in enumerate(results):
                fig.add_trace(go.Bar(
                    x=[r['algorithm']],
                    y=[r['exec_time'] * 1000],
                    name=r['algorithm'],
                    marker_color=COLORS[i % len(COLORS)],
                    text=[f"{r['exec_time']*1000:.2f} ms"],
                    textposition='outside',
                    textfont=dict(size=14, color='#2d3436')
                ))
            
            fig.update_layout(
                showlegend=False,
                height=400,
                yaxis_title="Time (ms)",
                xaxis_title="",
                plot_bgcolor='#ffffff',
                paper_bgcolor='#ffffff',
                font=dict(color='#2d3436'),
                yaxis=dict(gridcolor='#e9ecef'),
                margin=dict(t=40)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("### Results")
        
        results_df = pd.DataFrame([{
            'Algorithm': r['algorithm'],
            'Total Profit': f"${r['total_profit']:,}",
            'Items Selected': r['items_selected'],
            'Capacity Used': f"{r['total_weight']}/{capacity}",
            'Utilization': f"{r['utilization']:.1f}%",
            'Time': f"{r['exec_time']*1000:.3f} ms"
        } for r in results])
        
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        
        if run_greedy and run_dp:
            greedy_r = next((r for r in results if r['algorithm'] == 'Greedy'), None)
            dp_r = next((r for r in results if r['algorithm'] == 'Dynamic Programming'), None)
            
            if greedy_r and dp_r and dp_r['total_profit'] > 0:
                gap = ((dp_r['total_profit'] - greedy_r['total_profit']) / dp_r['total_profit']) * 100
                
                if gap > 0:
                    st.info(f"Optimality Gap: Greedy {gap:.2f}% is below the optimal solution (DP)")
                else:
                    st.success("Greedy achieves the optimal solution in this configuration")

# =============================================================================
# HALAMAN: DATA EXPLORER
# =============================================================================

elif page == "Data Explorer":
    st.title("Data Explorer")
    st.markdown("Exploration of dataset Superstore.")
    
    tab1, tab2 = st.tabs(["Raw Data", "Processed Data"])
    
    with tab1:
        st.markdown("### Real Dataset")
        st.markdown(f"Total: **{len(df_raw):,}** rows")
        st.dataframe(df_raw.head(100), use_container_width=True, height=400)
    
    with tab2:
        st.markdown("### Aggregated Data per Order")
        st.markdown(f"Total: **{len(df_processed):,}** orders")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Avg Quantity", f"{df_processed['Quantity'].mean():.1f}")
        with col2:
            st.metric("Avg Profit", f"${df_processed['Profit'].mean():.0f}")
        with col3:
            st.metric("Total Profit", f"${df_processed['Profit'].sum():,}")
        
        st.dataframe(df_processed, use_container_width=True, height=400)
        
        st.markdown("### Data Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(
                df_processed, x='Quantity', nbins=30,
                title='Distribusi Quantity',
                color_discrete_sequence=[COLORS[0]]
            )
            fig.update_layout(
                plot_bgcolor='#ffffff',
                paper_bgcolor='#ffffff',
                font=dict(color='#2d3436')
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(
                df_processed, x='Profit', nbins=30,
                title='Distribusi Profit',
                color_discrete_sequence=[COLORS[1]]
            )
            fig.update_layout(
                plot_bgcolor='#ffffff',
                paper_bgcolor='#ffffff',
                font=dict(color='#2d3436')
            )
            st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# HALAMAN: RUN OPTIMIZATION
# =============================================================================

elif page == "Run Optimization":
    st.title("Run Optimization")
    st.markdown("Run the experiment with the current configuration.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info(f"Dataset Size: **{dataset_size}** items")
    with col2:
        st.info(f"Capacity: **{capacity}** units")
    with col3:
        algos = []
        if run_greedy: algos.append("Greedy")
        if run_dp: algos.append("DP")
        if run_bf: algos.append("BF")
        st.info(f"Algorithm: **{', '.join(algos)}**")
    
    st.markdown("---")
    
    if st.button("Run Optimization", type="primary", use_container_width=True):
        
        with st.spinner("Running algorithm..."):
            results = []
            progress = st.progress(0)
            
            if run_greedy:
                results.append(greedy_knapsack(items, capacity))
                progress.progress(33)
            
            if run_dp:
                results.append(dp_knapsack(items, capacity))
                progress.progress(66)
            
            if run_bf and dataset_size <= 20:
                results.append(bruteforce_knapsack(items, capacity))
            
            progress.progress(100)
        
        st.success("Optimization finished!")
        
        for r in results:
            with st.expander(f"{r['algorithm']} - Profit: ${r['total_profit']:,}", expanded=True):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Profit", f"${r['total_profit']:,}")
                with col2:
                    st.metric("Items Selected", r['items_selected'])
                with col3:
                    st.metric("Execution Time", f"{r['exec_time']*1000:.2f} ms")
                
                if r['selected_items']:
                    st.markdown("**Items Selected:**")
                    items_df = pd.DataFrame(r['selected_items'], columns=['Order ID', 'Quantity', 'Profit'])
                    st.dataframe(items_df, use_container_width=True, hide_index=True)

# =============================================================================
# HALAMAN: HASIL ANALISIS
# =============================================================================

elif page == "Analysis Results":
    st.title("Analysis Results")
    st.markdown("Comparison of algorithm analysis.")
    
    st.markdown("### Multi-configuration Experiment")
    
    sizes = [20, 50, 100]
    caps = [100, 200, 300]
    
    all_results = []
    
    with st.spinner("Running Experiment..."):
        for size in sizes:
            test_items = create_items(df_processed, size)
            for cap in caps:
                r = greedy_knapsack(test_items, cap)
                r['size'] = size
                all_results.append(r)
                
                r = dp_knapsack(test_items, cap)
                r['size'] = size
                all_results.append(r)
    
    results_df = pd.DataFrame([{
        'Size': r['size'],
        'Capacity': r['capacity'],
        'Algorithm': r['algorithm'],
        'Profit': r['total_profit'],
        'Time (ms)': round(r['exec_time'] * 1000, 3)
    } for r in all_results])
    
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Profit vs Dataset Size")
        
        fig = px.line(
            results_df[results_df['Capacity'] == 200],
            x='Size', y='Profit', color='Algorithm',
            markers=True,
            color_discrete_sequence=[COLORS[0], COLORS[1]]
        )
        fig.update_layout(
            plot_bgcolor='#ffffff',
            paper_bgcolor='#ffffff',
            font=dict(color='#2d3436'),
            yaxis=dict(gridcolor='#e9ecef'),
            xaxis=dict(gridcolor='#e9ecef')
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### Runtime Scaling")
        
        fig = px.line(
            results_df[results_df['Capacity'] == 200],
            x='Size', y='Time (ms)', color='Algorithm',
            markers=True,
            color_discrete_sequence=[COLORS[0], COLORS[1]]
        )
        fig.update_layout(
            plot_bgcolor='#ffffff',
            paper_bgcolor='#ffffff',
            font=dict(color='#2d3436'),
            yaxis=dict(gridcolor='#e9ecef'),
            xaxis=dict(gridcolor='#e9ecef')
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### Optimality Gap Analysis")
    
    gap_data = []
    for size in sizes:
        for cap in caps:
            greedy_p = results_df[
                (results_df['Size'] == size) & 
                (results_df['Capacity'] == cap) & 
                (results_df['Algorithm'] == 'Greedy')
            ]['Profit'].values
            
            dp_p = results_df[
                (results_df['Size'] == size) & 
                (results_df['Capacity'] == cap) & 
                (results_df['Algorithm'] == 'Dynamic Programming')
            ]['Profit'].values
            
            if len(greedy_p) > 0 and len(dp_p) > 0 and dp_p[0] > 0:
                gap = ((dp_p[0] - greedy_p[0]) / dp_p[0]) * 100
                gap_data.append({
                    'Size': size,
                    'Capacity': cap,
                    'Gap (%)': round(gap, 2)
                })
    
    gap_df = pd.DataFrame(gap_data)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.dataframe(gap_df, use_container_width=True, hide_index=True)
    
    with col2:
        fig = px.bar(
            gap_df, x='Size', y='Gap (%)', color='Capacity',
            barmode='group',
            color_discrete_sequence=COLORS
        )
        fig.update_layout(
            plot_bgcolor='#ffffff',
            paper_bgcolor='#ffffff',
            font=dict(color='#2d3436'),
            yaxis=dict(gridcolor='#e9ecef')
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# HALAMAN: TENTANG
# =============================================================================

elif page == "About":
    st.title("About Application")
    
    st.markdown("""
    ### Sales Order Optimization
    
    This application compares three algorithms to solve the problem 
    **Sales Order Optimization** modeled as **0/1 Knapsack Problem**.
    
    ---
    
    ### Problem Formulation
    
    | Component | Description |
    |----------|-----------|
    | Value | Profit from every order |
    | Weight | Quantity from every order |
    | Capacity | Maximum total quantity |
    | Objective | Maximize profit |
    
    ---
    
    ### Algorithm
    
    | Algorithm | Complexity | Optimal |
    |-----------|--------------|---------|
    | Greedy | O(n log n) | No |
    | Dynamic Programming | O(n x W) | Yes |
    | Brute Force | O(2^n) | Yes |
    
    ---
    
    ### Utilization
    
    1. Set the dataset size and capacity in the sidebar
    2. Select the algorithm you want to run
    3. View results on the Dashboard
    4. Comparative analysis in Analysis Results
    """)
    
    st.markdown("---")
    st.caption("Algorithm Design and Analysis")
