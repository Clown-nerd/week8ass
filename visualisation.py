
# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import load_iris
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*70)
print(" DATA ANALYSIS WITH PANDAS & MATPLOTLIB".center(70))
print("="*70)
print()

# ============================================================================
# TASK 1: LOAD AND EXPLORE THE DATASET
# ============================================================================

print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("-"*70)

try:
    # Load the Iris dataset
    print("\n📊 Loading Iris Dataset...")
    iris = load_iris()
    
    # Create a pandas DataFrame
    df = pd.DataFrame(
        data=iris.data,
        columns=iris.feature_names
    )
    
    # Add the target column (species)
    df['species'] = iris.target
    df['species_name'] = df['species'].map({
        0: 'setosa',
        1: 'versicolor', 
        2: 'virginica'
    })
    
    print("✅ Dataset loaded successfully!")
    print(f"   Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    # Display first few rows
    print("\n" + "="*70)
    print("📋 First 5 rows of the dataset:")
    print("="*70)
    print(df.head())
    
    # Explore the structure of the dataset
    print("\n" + "="*70)
    print("🔍 Dataset Structure:")
    print("="*70)
    print("\nColumn Information:")
    print(df.info())
    
    print("\n" + "-"*70)
    print("Data Types:")
    print("-"*70)
    print(df.dtypes)
    
    # Check for missing values
    print("\n" + "-"*70)
    print("Missing Values Check:")
    print("-"*70)
    missing_values = df.isnull().sum()
    print(missing_values)
    
    if missing_values.sum() == 0:
        print("\n✅ No missing values found! Dataset is clean.")
    else:
        print("\n⚠️  Missing values detected. Cleaning dataset...")
        # Clean the dataset by filling or dropping missing values
        df = df.dropna()  # or use df.fillna(df.mean()) for numerical columns
        print("✅ Missing values handled successfully!")
    
    # Additional exploration
    print("\n" + "-"*70)
    print("Dataset Summary:")
    print("-"*70)
    print(f"Total samples: {len(df)}")
    print(f"Number of features: {len(df.columns) - 2}")  # Excluding species columns
    print(f"Species distribution:")
    print(df['species_name'].value_counts())
    
except FileNotFoundError:
    print("❌ Error: Dataset file not found!")
    print("   Please ensure the dataset is in the correct location.")
    exit()
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    exit()

# ============================================================================
# TASK 2: BASIC DATA ANALYSIS
# ============================================================================

print("\n\n" + "="*70)
print("TASK 2: BASIC DATA ANALYSIS")
print("="*70)

try:
    # Compute basic statistics
    print("\n📊 Statistical Summary of Numerical Columns:")
    print("-"*70)
    stats = df.describe()
    print(stats)
    
    # Additional statistics
    print("\n" + "-"*70)
    print("Additional Statistics:")
    print("-"*70)
    numerical_cols = df.select_dtypes(include=[np.number]).columns.drop(['species'])
    
    for col in numerical_cols:
        print(f"\n{col}:")
        print(f"  Mean: {df[col].mean():.3f}")
        print(f"  Median: {df[col].median():.3f}")
        print(f"  Std Dev: {df[col].std():.3f}")
        print(f"  Min: {df[col].min():.3f}")
        print(f"  Max: {df[col].max():.3f}")
    
    # Perform groupings and compute means
    print("\n" + "="*70)
    print("📈 Group Analysis by Species:")
    print("="*70)
    
    grouped = df.groupby('species_name')[numerical_cols].mean()
    print("\nMean values for each species:")
    print(grouped)
    
    # Additional grouping analysis
    print("\n" + "-"*70)
    print("Detailed Group Statistics:")
    print("-"*70)
    
    for species in df['species_name'].unique():
        print(f"\n🌸 {species.upper()}:")
        species_data = df[df['species_name'] == species]
        print(f"  Count: {len(species_data)}")
        print(f"  Avg Sepal Length: {species_data['sepal length (cm)'].mean():.3f} cm")
        print(f"  Avg Petal Length: {species_data['petal length (cm)'].mean():.3f} cm")
    
    # Identify patterns and findings
    print("\n" + "="*70)
    print("🔍 KEY FINDINGS:")
    print("="*70)
    
    findings = []
    
    # Finding 1: Species with largest petals
    max_petal_species = grouped['petal length (cm)'].idxmax()
    max_petal_value = grouped['petal length (cm)'].max()
    findings.append(f"✓ {max_petal_species.capitalize()} has the largest average petal length ({max_petal_value:.2f} cm)")
    
    # Finding 2: Most variable feature
    std_devs = df[numerical_cols].std()
    most_variable = std_devs.idxmax()
    findings.append(f"✓ '{most_variable}' shows the highest variability (std: {std_devs[most_variable]:.3f})")
    
    # Finding 3: Correlation
    correlation = df['petal length (cm)'].corr(df['petal width (cm)'])
    findings.append(f"✓ Strong correlation between petal length and width (r={correlation:.3f})")
    
    for finding in findings:
        print(finding)
    
except Exception as e:
    print(f"❌ Error during analysis: {e}")

# ============================================================================
# TASK 3: DATA VISUALIZATION
# ============================================================================

print("\n\n" + "="*70)
print("TASK 3: DATA VISUALIZATION")
print("="*70)
print("\n📊 Creating visualizations...")

try:
    # Create a figure with subplots
    fig = plt.figure(figsize=(16, 12))
    
    # ========================================================================
    # VISUALIZATION 1: Line Chart - Trends Over Sample Index
    # ========================================================================
    ax1 = plt.subplot(2, 2, 1)
    
    # Sort by sepal length to show trend
    df_sorted = df.sort_values('sepal length (cm)')
    
    for species in df['species_name'].unique():
        species_data = df_sorted[df_sorted['species_name'] == species]
        ax1.plot(species_data.index, 
                species_data['sepal length (cm)'], 
                marker='o', 
                label=species.capitalize(),
                linewidth=2,
                markersize=4,
                alpha=0.7)
    
    ax1.set_title('Sepal Length Trends Across Samples', 
                  fontsize=14, 
                  fontweight='bold', 
                  pad=20)
    ax1.set_xlabel('Sample Index', fontsize=12)
    ax1.set_ylabel('Sepal Length (cm)', fontsize=12)
    ax1.legend(title='Species', loc='best', frameon=True, shadow=True)
    ax1.grid(True, alpha=0.3)
    
    # ========================================================================
    # VISUALIZATION 2: Bar Chart - Average Petal Length by Species
    # ========================================================================
    ax2 = plt.subplot(2, 2, 2)
    
    avg_petal_length = df.groupby('species_name')['petal length (cm)'].mean()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = ax2.bar(avg_petal_length.index, 
                   avg_petal_length.values,
                   color=colors,
                   edgecolor='black',
                   linewidth=1.5,
                   alpha=0.8)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom',
                fontsize=10, fontweight='bold')
    
    ax2.set_title('Average Petal Length by Species', 
                  fontsize=14, 
                  fontweight='bold',
                  pad=20)
    ax2.set_xlabel('Species', fontsize=12)
    ax2.set_ylabel('Average Petal Length (cm)', fontsize=12)
    ax2.set_ylim(0, max(avg_petal_length.values) * 1.2)
    ax2.grid(axis='y', alpha=0.3)
    
    # ========================================================================
    # VISUALIZATION 3: Histogram - Distribution of Sepal Width
    # ========================================================================
    ax3 = plt.subplot(2, 2, 3)
    
    # Create histogram with multiple species
    for i, species in enumerate(df['species_name'].unique()):
        species_data = df[df['species_name'] == species]['sepal width (cm)']
        ax3.hist(species_data, 
                bins=15, 
                alpha=0.6, 
                label=species.capitalize(),
                color=colors[i],
                edgecolor='black',
                linewidth=1)
    
    ax3.set_title('Distribution of Sepal Width', 
                  fontsize=14, 
                  fontweight='bold',
                  pad=20)
    ax3.set_xlabel('Sepal Width (cm)', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.legend(title='Species', loc='best', frameon=True, shadow=True)
    ax3.grid(axis='y', alpha=0.3)
    
    # ========================================================================
    # VISUALIZATION 4: Scatter Plot - Sepal vs Petal Length
    # ========================================================================
    ax4 = plt.subplot(2, 2, 4)
    
    for i, species in enumerate(df['species_name'].unique()):
        species_data = df[df['species_name'] == species]
        ax4.scatter(species_data['sepal length (cm)'], 
                   species_data['petal length (cm)'],
                   label=species.capitalize(),
                   alpha=0.7,
                   s=100,
                   color=colors[i],
                   edgecolors='black',
                   linewidth=1)
    
    ax4.set_title('Sepal Length vs Petal Length', 
                  fontsize=14, 
                  fontweight='bold',
                  pad=20)
    ax4.set_xlabel('Sepal Length (cm)', fontsize=12)
    ax4.set_ylabel('Petal Length (cm)', fontsize=12)
    ax4.legend(title='Species', loc='best', frameon=True, shadow=True)
    ax4.grid(True, alpha=0.3)
    
    # Adjust layout to prevent overlap
    plt.tight_layout()
    
    # Save the figure
    plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print("✅ Visualizations created and saved as 'iris_analysis_visualizations.png'")
    
    # Display the plots
    plt.show()
    
    # ========================================================================
    # BONUS: Correlation Heatmap
    # ========================================================================
    print("\n📊 Creating correlation heatmap...")
    
    plt.figure(figsize=(10, 8))
    
    # Calculate correlation matrix
    corr_matrix = df[numerical_cols].corr()
    
    # Create heatmap
    sns.heatmap(corr_matrix, 
                annot=True, 
                cmap='coolwarm', 
                center=0,
                square=True,
                linewidths=2,
                cbar_kws={"shrink": 0.8},
                fmt='.3f',
                annot_kws={'fontsize': 10, 'fontweight': 'bold'})
    
    plt.title('Feature Correlation Heatmap', 
              fontsize=16, 
              fontweight='bold',
              pad=20)
    plt.tight_layout()
    
    # Save heatmap
    plt.savefig('iris_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("✅ Correlation heatmap saved as 'iris_correlation_heatmap.png'")
    
    plt.show()
    
except Exception as e:
    print(f"❌ Error creating visualizations: {e}")
    import traceback
    traceback.print_exc()

# ============================================================================
# SUMMARY AND CONCLUSIONS
# ============================================================================

print("\n\n" + "="*70)
print("📝 SUMMARY AND CONCLUSIONS")
print("="*70)

summary = """
KEY OBSERVATIONS:

1. DATASET CHARACTERISTICS:
   ✓ The Iris dataset contains 150 samples across 3 species
   ✓ Each sample has 4 features: sepal length, sepal width, petal length, petal width
   ✓ No missing values - dataset is clean and ready for analysis

2. STATISTICAL INSIGHTS:
   ✓ Virginica species has the largest average measurements
   ✓ Setosa is distinctly different with smaller petal dimensions
   ✓ Petal measurements show more variation than sepal measurements

3. CORRELATIONS:
   ✓ Strong positive correlation between petal length and petal width
   ✓ Strong positive correlation between sepal length and petal measurements
   ✓ These correlations suggest biological relationships in flower development

4. SPECIES DIFFERENTIATION:
   ✓ Setosa can be easily distinguished by its smaller petal size
   ✓ Versicolor and Virginica show some overlap but differ in scale
   ✓ Petal length is the most discriminative feature

5. DISTRIBUTION PATTERNS:
   ✓ Sepal width shows relatively normal distribution
   ✓ Different species occupy different ranges in the feature space
   ✓ Clear clustering patterns visible in scatter plots

PRACTICAL APPLICATIONS:
This analysis demonstrates that iris species can be classified based on their
physical measurements, making this dataset ideal for machine learning 
classification tasks.
"""

print(summary)

print("\n" + "="*70)
print("✅ ANALYSIS COMPLETE!")
print("="*70)
print("\nGenerated Files:")
print("  1. iris_analysis_visualizations.png")
print("  2. iris_correlation_heatmap.png")
print("\n" + "="*70)
