# -*- coding: utf-8 -*-
"""Wealth Forecaster - Fixed Version"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import math
from datetime import datetime, timedelta
import json

# Page config
st.set_page_config(
    page_title="💰 Wealth Forecaster",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for elegant design
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #2563eb, #3b82f6);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #2563eb;
        margin-bottom: 1rem;
    }
    .success-card {
        background: #f0fdf4;
        border-left: 4px solid #10b981;
    }
    .warning-card {
        background: #fefce8;
        border-left: 4px solid #f59e0b;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0px 20px;
        background-color: #f8fafc;
        border-radius: 4px 4px 0px 0px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2563eb;
        color: white;
    }
    div[data-testid="metric-container"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #2563eb;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    if 'accounts_data' not in st.session_state:
        st.session_state.accounts_data = []
    if 'goals_data' not in st.session_state:
        st.session_state.goals_data = {}
    if 'risk_profile' not in st.session_state:
        st.session_state.risk_profile = {}
    if 'forecast_results' not in st.session_state:
        st.session_state.forecast_results = None
    if 'current_tab' not in st.session_state:
        st.session_state.current_tab = 0

# Financial calculations
class WealthForecaster:
    def __init__(self):
        self.tax_brackets_2024 = [
            (0, 11600, 0.10),
            (11600, 47150, 0.12),
            (47150, 100525, 0.22),
            (100525, 191675, 0.24),
            (191675, 243725, 0.32),
            (243725, 609350, 0.35),
            (609350, float('inf'), 0.37)
        ]

    def calculate_tax_rate(self, income):
        """Calculate effective tax rate based on 2024 tax brackets"""
        total_tax = 0
        remaining_income = income

        for lower, upper, rate in self.tax_brackets_2024:
            if remaining_income <= 0:
                break
            taxable_in_bracket = min(remaining_income, upper - lower)
            total_tax += taxable_in_bracket * rate
            remaining_income -= taxable_in_bracket

        return total_tax / income if income > 0 else 0

    def monte_carlo_simulation(self, accounts_data, goals_data, risk_profile, years=30, simulations=1000):
        """Comprehensive Monte Carlo wealth simulation - OPTIMIZED"""
        
        # Calculate total current wealth by account type
        total_wealth = sum(acc['balance'] for acc in accounts_data)
        if total_wealth == 0:
            return None

        # Asset allocation and expected returns
        account_returns = {
            'Banking': {'mean': 0.02, 'std': 0.01},
            'Taxable Investment': {'mean': 0.07, 'std': 0.16},
            'Traditional 401k': {'mean': 0.07, 'std': 0.16},
            'Roth 401k': {'mean': 0.07, 'std': 0.16},
            'Traditional IRA': {'mean': 0.07, 'std': 0.16},
            'Roth IRA': {'mean': 0.07, 'std': 0.16},
            'HSA': {'mean': 0.06, 'std': 0.14},
            'Cryptocurrency': {'mean': 0.12, 'std': 0.50},
            'Real Estate': {'mean': 0.05, 'std': 0.12}
        }

        # Risk adjustment based on profile
        risk_multiplier = {
            'Conservative': 0.7,
            'Moderate': 1.0,
            'Aggressive': 1.3
        }.get(risk_profile.get('tolerance', 'Moderate'), 1.0)

        # Calculate weighted return for portfolio (once, outside the loop)
        total_balance = sum(acc['balance'] for acc in accounts_data)
        weighted_return = 0
        weighted_std = 0

        for acc in accounts_data:
            if total_balance > 0:
                weight = acc['balance'] / total_balance
                acc_type = acc['type']
                if acc_type in account_returns:
                    mean_return = account_returns[acc_type]['mean'] * risk_multiplier
                    std_return = account_returns[acc_type]['std']
                    weighted_return += weight * mean_return
                    weighted_std += weight * (std_return ** 2)

        weighted_std = math.sqrt(weighted_std)

        # Annual contribution and expense data
        annual_income = goals_data.get('annual_income', 100000)
        annual_expenses = goals_data.get('annual_expenses', 80000)
        annual_savings = annual_income - annual_expenses

        # Pre-generate all random values at once (vectorized approach)
        annual_returns = np.random.normal(weighted_return, weighted_std, (simulations, years))
        inflation_rates = np.random.uniform(0.02, 0.04, (simulations, years))
        
        # Simulation arrays
        results = np.zeros((simulations, years + 1))
        results[:, 0] = total_wealth

        # Vectorized simulation
        for year in range(1, years + 1):
            # Apply return and add savings
            results[:, year] = results[:, year-1] * (1 + annual_returns[:, year-1]) + annual_savings * (1 + inflation_rates[:, :year].sum(axis=1))
            results[:, year] = np.maximum(0, results[:, year])  # Prevent negative wealth

        # Calculate percentiles
        percentiles = {}
        for p in [10, 25, 50, 75, 90]:
            percentiles[p] = np.percentile(results, p, axis=0)

        return {
            'results': results,
            'percentiles': percentiles,
            'years': years,
            'total_simulations': simulations,
            'final_median': np.median(results[:, -1]),
            'success_rate': np.mean(results[:, -1] > goals_data.get('target_wealth', total_wealth * 2))
        }

    def calculate_retirement_withdrawal_strategy(self, accounts_data, retirement_age, life_expectancy=95):
        """Calculate optimal withdrawal strategy for retirement"""
        
        retirement_accounts = [acc for acc in accounts_data if 'IRA' in acc['type'] or '401k' in acc['type']]
        taxable_accounts = [acc for acc in accounts_data if acc['type'] == 'Taxable Investment']
        
        strategy = {
            'recommended_order': [
                '1. Taxable accounts first (lowest tax impact)',
                '2. Traditional IRA/401k (taxed as ordinary income)',
                '3. Roth IRA/401k last (tax-free withdrawals)'
            ],
            'required_minimum_distributions': retirement_age >= 73,
            'total_retirement_balance': sum(acc['balance'] for acc in retirement_accounts)
        }
        
        return strategy

# Initialize the app
init_session_state()

# Header
st.markdown("""
<div class="main-header">
    <h1>💰 Comprehensive Wealth Forecaster</h1>
    <p>Monte Carlo Simulations | Tax Optimization | Retirement Planning</p>
</div>
""", unsafe_allow_html=True)

# Main tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Portfolio Overview",
    "💼 Account Management",
    "🎯 Goals & Risk Profile",
    "🔮 Monte Carlo Forecast",
    "📈 Recommendations"
])

with tab1:
    st.header("Portfolio Overview")
    
    if not st.session_state.accounts_data:
        st.info("👋 Get started by adding your accounts in the Account Management tab!")
    else:
        # Calculate totals
        total_wealth = sum(acc['balance'] for acc in st.session_state.accounts_data)
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Portfolio Value", f"${total_wealth:,.0f}")
        
        with col2:
            num_accounts = len(st.session_state.accounts_data)
            st.metric("Number of Accounts", num_accounts)
        
        with col3:
            if st.session_state.goals_data.get('target_wealth'):
                progress = (total_wealth / st.session_state.goals_data['target_wealth']) * 100
                st.metric("Goal Progress", f"{progress:.1f}%")
        
        # Account breakdown
        st.subheader("Account Breakdown")
        
        account_df = pd.DataFrame([
            {
                'Account': acc['name'],
                'Type': acc['type'],
                'Balance': acc['balance'],
                'Stocks %': acc.get('stocks_pct', 0),
                'Bonds %': acc.get('bonds_pct', 0)
            }
            for acc in st.session_state.accounts_data
        ])
        
        st.dataframe(account_df, use_container_width=True, hide_index=True)
        
        # Pie chart of account types
        fig = px.pie(
            values=[acc['balance'] for acc in st.session_state.accounts_data],
            names=[acc['type'] for acc in st.session_state.accounts_data],
            title="Portfolio Distribution by Account Type"
        )
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("Account Management")
    
    st.subheader("Add New Account")
    
    with st.form("add_account_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        
        with col1:
            account_name = st.text_input("Account Name", placeholder="e.g., Vanguard 401k")
            account_type = st.selectbox(
                "Account Type",
                ['Banking', 'Taxable Investment', 'Traditional 401k', 'Roth 401k',
                 'Traditional IRA', 'Roth IRA', 'HSA', 'Cryptocurrency', 'Real Estate']
            )
            balance = st.number_input("Current Balance ($)", min_value=0.0, step=1000.0)
        
        with col2:
            stocks_pct = st.slider("Stocks %", 0, 100, 70)
            bonds_pct = st.slider("Bonds %", 0, 100, 30)
            other_pct = 100 - stocks_pct - bonds_pct
            
            if other_pct < 0:
                st.error("Stocks + Bonds cannot exceed 100%")
        
        submitted = st.form_submit_button("Add Account", type="primary")
        
        if submitted and account_name and balance > 0:
            if stocks_pct + bonds_pct <= 100:
                new_account = {
                    'name': account_name,
                    'type': account_type,
                    'balance': balance,
                    'stocks_pct': stocks_pct,
                    'bonds_pct': bonds_pct,
                    'other_pct': other_pct
                }
                st.session_state.accounts_data.append(new_account)
                st.success(f"✅ Added {account_name}!")
                st.rerun()
    
    # Display existing accounts
    if st.session_state.accounts_data:
        st.subheader("Your Accounts")
        
        for idx, acc in enumerate(st.session_state.accounts_data):
            col1, col2 = st.columns([4, 1])
            
            with col1:
                st.write(f"**{acc['name']}** ({acc['type']})")
                st.write(f"Balance: ${acc['balance']:,.0f} | Stocks: {acc['stocks_pct']}% | Bonds: {acc['bonds_pct']}%")
            
            with col2:
                if st.button("🗑️ Delete", key=f"delete_{idx}"):
                    st.session_state.accounts_data.pop(idx)
                    st.rerun()
            
            st.divider()

with tab3:
    st.header("Financial Goals & Risk Profile")
    
    st.subheader("Financial Goals")
    
    with st.form("goals_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            annual_income = st.number_input(
                "Annual Income ($)",
                min_value=0,
                value=st.session_state.goals_data.get('annual_income', 100000),
                step=5000
            )
            
            annual_expenses = st.number_input(
                "Annual Expenses ($)",
                min_value=0,
                value=st.session_state.goals_data.get('annual_expenses', 80000),
                step=5000
            )
            
            target_wealth = st.number_input(
                "Target Wealth ($)",
                min_value=0,
                value=st.session_state.goals_data.get('target_wealth', 1000000),
                step=50000
            )
        
        with col2:
            retirement_age = st.number_input(
                "Target Retirement Age",
                min_value=50,
                max_value=80,
                value=st.session_state.goals_data.get('retirement_age', 65)
            )
            
            current_age = st.number_input(
                "Current Age",
                min_value=18,
                max_value=80,
                value=st.session_state.goals_data.get('current_age', 35)
            )
        
        if st.form_submit_button("Save Goals", type="primary"):
            st.session_state.goals_data = {
                'annual_income': annual_income,
                'annual_expenses': annual_expenses,
                'target_wealth': target_wealth,
                'retirement_age': retirement_age,
                'current_age': current_age
            }
            st.success("✅ Goals saved!")
    
    st.subheader("Risk Profile")
    
    with st.form("risk_profile_form"):
        risk_tolerance = st.select_slider(
            "Risk Tolerance",
            options=['Conservative', 'Moderate', 'Aggressive'],
            value=st.session_state.risk_profile.get('tolerance', 'Moderate')
        )
        
        time_horizon = st.slider(
            "Investment Time Horizon (years)",
            min_value=1,
            max_value=50,
            value=st.session_state.risk_profile.get('time_horizon', 30)
        )
        
        if st.form_submit_button("Save Risk Profile", type="primary"):
            st.session_state.risk_profile = {
                'tolerance': risk_tolerance,
                'time_horizon': time_horizon
            }
            st.success("✅ Risk profile saved!")

with tab4:
    st.header("Monte Carlo Wealth Forecast")
    
    if not st.session_state.accounts_data:
        st.warning("⚠️ Please add accounts in the Account Management tab first.")
    else:
        st.subheader("Simulation Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            forecast_years = st.slider("Forecast Period (years)", 5, 50, 30)
        
        with col2:
            simulations = st.select_slider(
                "Number of Simulations",
                options=[100, 500, 1000, 5000],
                value=1000,
                help="More simulations = more accuracy but slower"
            )
        
        if st.button("🔮 Run Monte Carlo Simulation", type="primary"):
            with st.spinner("Running simulations... This may take a moment."):
                forecaster = WealthForecaster()
                results = forecaster.monte_carlo_simulation(
                    st.session_state.accounts_data,
                    st.session_state.goals_data,
                    st.session_state.risk_profile,
                    years=forecast_years,
                    simulations=simulations
                )
                st.session_state.forecast_results = results
        
        if st.session_state.forecast_results:
            results = st.session_state.forecast_results
            
            # Key metrics
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric(
                    "Median Final Wealth",
                    f"${results['final_median']:,.0f}"
                )
            with col_b:
                st.metric(
                    "Success Rate",
                    f"{results['success_rate']*100:.1f}%"
                )
            with col_c:
                current_wealth = sum(acc['balance'] for acc in st.session_state.accounts_data)
                growth_multiple = results['final_median'] / current_wealth if current_wealth > 0 else 0
                st.metric(
                    "Wealth Multiple",
                    f"{growth_multiple:.1f}x"
                )
            
            # Forecast visualization
            years = list(range(results['years'] + 1))
            
            # Create wealth projection chart
            fig = go.Figure()
            
            # Add percentile bands
            fig.add_trace(go.Scatter(
                x=years, y=results['percentiles'][90],
                fill=None, mode='lines', line_color='rgba(0,100,80,0)',
                showlegend=False
            ))
            
            fig.add_trace(go.Scatter(
                x=years, y=results['percentiles'][10],
                fill='tonexty', mode='lines', line_color='rgba(0,100,80,0)',
                name='80% Confidence Band', fillcolor='rgba(37,99,235,0.1)'
            ))
            
            fig.add_trace(go.Scatter(
                x=years, y=results['percentiles'][75],
                fill=None, mode='lines', line_color='rgba(0,100,80,0)',
                showlegend=False
            ))
            
            fig.add_trace(go.Scatter(
                x=years, y=results['percentiles'][25],
                fill='tonexty', mode='lines', line_color='rgba(0,100,80,0)',
                name='50% Confidence Band', fillcolor='rgba(37,99,235,0.2)'
            ))
            
            # Median line
            fig.add_trace(go.Scatter(
                x=years, y=results['percentiles'][50],
                mode='lines', name='Median Projection',
                line=dict(color='#2563eb', width=3)
            ))
            
            # Target wealth line if set
            if st.session_state.goals_data.get('target_wealth'):
                target = st.session_state.goals_data['target_wealth']
                fig.add_hline(
                    y=target, line_dash="dash", line_color="green",
                    annotation_text=f"Target: ${target:,.0f}"
                )
            
            fig.update_layout(
                title="Monte Carlo Wealth Projection",
                xaxis_title="Years",
                yaxis_title="Portfolio Value ($)",
                height=500,
                hovermode='x unified'
            )
            
            fig.update_yaxis(tickformat='$,.0f')
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Probability analysis
            st.subheader("Probability Analysis")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Wealth Ranges (Final Year):**")
                wealth_ranges = [
                    ("10th percentile", results['percentiles'][10][-1]),
                    ("25th percentile", results['percentiles'][25][-1]),
                    ("50th percentile (median)", results['percentiles'][50][-1]),
                    ("75th percentile", results['percentiles'][75][-1]),
                    ("90th percentile", results['percentiles'][90][-1])
                ]
                
                for label, value in wealth_ranges:
                    st.write(f"- {label}: ${value:,.0f}")
            
            with col2:
                # Goal achievement analysis
                if st.session_state.goals_data.get('target_wealth'):
                    target = st.session_state.goals_data['target_wealth']
                    
                    final_values = results['results'][:, -1]
                    prob_target = np.mean(final_values >= target) * 100
                    prob_double_target = np.mean(final_values >= target * 2) * 100
                    prob_half_target = np.mean(final_values >= target * 0.5) * 100
                    
                    st.markdown("**Goal Achievement Probability:**")
                    st.write(f"- Reach target (${target:,.0f}): {prob_target:.1f}%")
                    st.write(f"- Double target: {prob_double_target:.1f}%")
                    st.write(f"- At least half target: {prob_half_target:.1f}%")

with tab5:
    st.header("Portfolio Optimization & Recommendations")
    
    if not st.session_state.forecast_results:
        st.warning("⚠️ Please run the Monte Carlo forecast first to get personalized recommendations.")
    else:
        forecaster = WealthForecaster()
        
        # Portfolio Analysis
        st.subheader("Current Portfolio Analysis")
        
        total_wealth = sum(acc['balance'] for acc in st.session_state.accounts_data)
        
        # Account type breakdown
        account_summary = {}
        for acc in st.session_state.accounts_data:
            acc_type = acc['type']
            if acc_type not in account_summary:
                account_summary[acc_type] = 0
            account_summary[acc_type] += acc['balance']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Account Type Distribution:**")
            for acc_type, balance in account_summary.items():
                percentage = (balance / total_wealth) * 100
                st.write(f"- {acc_type}: ${balance:,.0f} ({percentage:.1f}%)")
        
        with col2:
            # Asset allocation across all investment accounts
            total_stocks = sum(acc['balance'] * acc.get('stocks_pct', 0)/100
                             for acc in st.session_state.accounts_data)
            total_bonds = sum(acc['balance'] * acc.get('bonds_pct', 0)/100
                            for acc in st.session_state.accounts_data)
            
            investment_total = total_stocks + total_bonds
            
            if investment_total > 0:
                st.markdown("**Overall Asset Allocation:**")
                stocks_pct = (total_stocks / investment_total) * 100
                bonds_pct = (total_bonds / investment_total) * 100
                st.write(f"- Stocks: {stocks_pct:.1f}%")
                st.write(f"- Bonds: {bonds_pct:.1f}%")
        
        # Recommendations
        st.subheader("🎯 Personalized Recommendations")
        
        recommendations = []
        
        # Tax optimization recommendations
        traditional_retirement = sum(acc['balance'] for acc in st.session_state.accounts_data
                                   if 'Traditional' in acc['type'])
        roth_retirement = sum(acc['balance'] for acc in st.session_state.accounts_data
                            if 'Roth' in acc['type'])
        
        if traditional_retirement > roth_retirement * 3:
            recommendations.append({
                'title': '🔄 Consider Roth Conversions',
                'description': 'You have a high Traditional:Roth ratio. Consider converting some Traditional IRA/401k funds to Roth during low-income years.',
                'impact': 'High',
                'type': 'tax'
            })
        
        # Emergency fund check
        cash_accounts = sum(acc['balance'] for acc in st.session_state.accounts_data
                          if acc['type'] == 'Banking')
        monthly_expenses = st.session_state.goals_data.get('annual_expenses', 80000) / 12
        emergency_fund_months = cash_accounts / monthly_expenses if monthly_expenses > 0 else 0
        
        if emergency_fund_months < 3:
            recommendations.append({
                'title': '🚨 Build Emergency Fund',
                'description': f'You have {emergency_fund_months:.1f} months of expenses saved. Target 3-6 months.',
                'impact': 'High',
                'type': 'safety'
            })
        elif emergency_fund_months > 12:
            recommendations.append({
                'title': '💰 Reduce Excess Cash',
                'description': f'You have {emergency_fund_months:.1f} months of expenses in cash. Consider investing excess.',
                'impact': 'Medium',
                'type': 'optimization'
            })
        
        # Asset allocation recommendations
        if investment_total > 0:
            if stocks_pct < 60 and st.session_state.risk_profile.get('tolerance') == 'Aggressive':
                recommendations.append({
                    'title': '📊 Increase Stock Allocation',
                    'description': f'Your stock allocation ({stocks_pct:.1f}%) is conservative for your aggressive risk profile.',
                    'impact': 'Medium',
                    'type': 'allocation'
                })
            elif stocks_pct > 80 and st.session_state.risk_profile.get('tolerance') == 'Conservative':
                recommendations.append({
                    'title': '🛡️ Reduce Stock Exposure',
                    'description': f'Your stock allocation ({stocks_pct:.1f}%) is high for your conservative risk profile.',
                    'impact': 'High',
                    'type': 'allocation'
                })
        
        # Display recommendations
        if recommendations:
            for rec in recommendations:
                impact_color = {
                    'High': '🔴',
                    'Medium': '🟡',
                    'Low': '🟢'
                }.get(rec['impact'], '⚪')
                
                st.markdown(f"### {rec['title']}")
                st.markdown(f"{impact_color} **Impact:** {rec['impact']}")
                st.markdown(rec['description'])
                st.divider()
        else:
            st.success("✅ Your portfolio looks well-balanced! Keep up the good work.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #64748b; padding: 2rem;'>
    <p>💡 <strong>Disclaimer:</strong> This tool provides educational estimates only. Consult with a licensed financial advisor for personalized advice.</p>
    <p>Made with ❤️ using Streamlit</p>
</div>
""", unsafe_allow_html=True)
