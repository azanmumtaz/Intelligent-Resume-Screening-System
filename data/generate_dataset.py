"""
Synthetic Resume Screening Dataset Generator
=============================================
Generates a dataset compatible with the Kaggle "Resume Screening Dataset (200K Candidates)" schema.

If you have the actual Kaggle dataset, simply place it as data/candidates.csv and skip this script.
Otherwise, run this to generate a realistic synthetic dataset for development and testing.

Usage:
    python data/generate_dataset.py
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

N = 5000  # Number of candidates to generate


def generate_dataset():
    """Generate a synthetic HR dataset matching Kaggle's resume screening schema."""
    
    print("🔧 Generating Synthetic Resume Screening Dataset...")
    print(f"   Candidates: {N:,}")
    
    # ─── Core Features ────────────────────────────────────────
    age = np.random.randint(20, 45, N)
    
    education_level = np.random.choice(
        ['Bachelor', 'Master', 'PhD'], N, p=[0.55, 0.35, 0.10]
    )
    
    university_tier = np.random.choice(
        ['Tier 1', 'Tier 2', 'Tier 3'], N, p=[0.20, 0.50, 0.30]
    )
    
    # CGPA: normally distributed around 3.0 on a 4.0 scale
    cgpa = np.round(np.clip(np.random.normal(3.0, 0.45, N), 2.0, 4.0), 2)
    
    # Internships: 0-5, skewed towards lower values
    internships = np.random.choice(range(0, 6), N, p=[0.20, 0.30, 0.25, 0.15, 0.07, 0.03])
    
    # Projects: 0-10
    projects = np.random.choice(range(0, 11), N, 
        p=[0.05, 0.10, 0.15, 0.18, 0.17, 0.13, 0.10, 0.06, 0.03, 0.02, 0.01])
    
    # Certifications: 0-6
    certifications = np.random.choice(range(0, 7), N,
        p=[0.15, 0.25, 0.25, 0.18, 0.10, 0.05, 0.02])
    
    # Years of experience: exponential distribution, realistically 0-15
    experience_years = np.round(np.clip(np.random.exponential(3.5, N), 0, 15), 1)
    
    # Programming languages known: 1-5
    programming_languages = np.random.choice(range(1, 6), N, p=[0.15, 0.30, 0.30, 0.18, 0.07])
    
    # Hackathons attended: 0-5
    hackathons = np.random.choice(range(0, 6), N, p=[0.35, 0.30, 0.20, 0.10, 0.04, 0.01])
    
    # Research papers published: Poisson distributed
    research_papers = np.clip(np.random.poisson(0.4, N), 0, 5)
    
    # Skills score: 0-100, normally distributed
    skills_score = np.round(np.clip(np.random.normal(58, 16, N), 0, 100), 1)
    
    # Soft skills (communication) score: 0-100
    soft_skills_score = np.round(np.clip(np.random.normal(55, 18, N), 0, 100), 1)
    
    # Resume length: word count
    resume_length_words = np.random.randint(150, 1200, N)
    
    # Company type preference
    company_type = np.random.choice(
        ['Product', 'Service', 'Startup', 'MNC', 'Government'], N,
        p=[0.25, 0.20, 0.20, 0.25, 0.10]
    )
    
    # ─── Compute Hiring Outcome ───────────────────────────────
    # Create a realistic hiring signal based on weighted features
    education_bonus = np.where(education_level == 'PhD', 15,
                      np.where(education_level == 'Master', 8, 0))
    
    university_bonus = np.where(university_tier == 'Tier 1', 12,
                       np.where(university_tier == 'Tier 2', 5, 0))
    
    # Composite "true quality" score with non-linear effects
    quality = (
        cgpa / 4.0 * 18 +                          # Academic performance
        experience_years / 15 * 22 +                 # Work experience
        skills_score / 100 * 20 +                     # Technical skill
        soft_skills_score / 100 * 10 +                # Communication
        projects / 10 * 10 +                          # Project exposure
        certifications / 6 * 8 +                      # Certifications
        internships / 5 * 7 +                         # Internship experience
        education_bonus * 0.25 +                      # Education level bonus
        university_bonus * 0.20 +                     # University prestige
        hackathons / 5 * 3 +                          # Hackathon participation
        (cgpa / 4.0) * (skills_score / 100) * 8 +    # Interaction: academics x skills
        np.random.normal(0, 4, N)                     # Random noise
    )
    
    # Normalize quality to 0-100  
    quality = np.clip(quality, 0, 100)
    
    # Hiring is based on quality with a logistic threshold
    threshold = np.percentile(quality, 58)  # ~42% hiring rate
    hire_probability = 1 / (1 + np.exp(-(quality - threshold) / 3.5))
    hired = (np.random.random(N) < hire_probability).astype(int)
    
    # ─── Build DataFrame ──────────────────────────────────────
    df = pd.DataFrame({
        'candidate_id': range(1, N + 1),
        'age': age,
        'education_level': education_level,
        'university_tier': university_tier,
        'cgpa': cgpa,
        'internships': internships,
        'projects': projects,
        'certifications': certifications,
        'experience_years': experience_years,
        'programming_languages': programming_languages,
        'hackathons': hackathons,
        'research_papers': research_papers,
        'skills_score': skills_score,
        'soft_skills_score': soft_skills_score,
        'resume_length_words': resume_length_words,
        'company_type': company_type,
        'hired': hired,
    })
    
    # ─── Save ─────────────────────────────────────────────────
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, 'candidates.csv')
    df.to_csv(output_path, index=False)
    
    # ─── Summary ──────────────────────────────────────────────
    print(f"\n✅ Dataset generated successfully!")
    print(f"   📁 Saved to: {output_path}")
    print(f"   📊 Shape: {df.shape}")
    print(f"   🎯 Hired: {hired.sum():,} ({hired.mean()*100:.1f}%)")
    print(f"   ❌ Rejected: {(N - hired.sum()):,} ({(1 - hired.mean())*100:.1f}%)")
    print(f"\n   Feature Summary:")
    print(f"   {'Feature':<25} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
    print(f"   {'-'*57}")
    for col in ['cgpa', 'experience_years', 'internships', 'projects', 
                'certifications', 'skills_score', 'soft_skills_score']:
        print(f"   {col:<25} {df[col].mean():>8.2f} {df[col].std():>8.2f} "
              f"{df[col].min():>8.1f} {df[col].max():>8.1f}")
    
    return df


if __name__ == '__main__':
    generate_dataset()
