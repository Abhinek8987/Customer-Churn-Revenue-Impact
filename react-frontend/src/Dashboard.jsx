import React, { useEffect, useState, useRef } from 'react';
import axios from 'axios';
import { motion } from 'framer-motion';
import {
    Users, TrendingDown, DollarSign, AlertTriangle,
    Download, FileText, Activity, Target
} from 'lucide-react';
import {
    BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
    PieChart, Pie, Cell, LineChart, Line, CartesianGrid, Legend
} from 'recharts';
import html2canvas from 'html2canvas';
import { jsPDF } from 'jspdf';

const API_BASE_URL = 'http://localhost:8000';

function StatCard({ title, value, subtitle, icon: Icon, colorClass, delay = 0 }) {
    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay }}
            className="glass-card p-6 flex flex-col justify-between"
        >
            <div className="flex justify-between items-start mb-4">
                <div>
                    <p className="text-slate-400 text-xs font-bold uppercase tracking-wider mb-1">{title}</p>
                    <h3 className={`text-3xl font-extrabold ${colorClass}`}>{value}</h3>
                </div>
                <div className={`p-3 rounded-xl bg-opacity-10 ${colorClass.replace('text', 'bg')}`}>
                    <Icon className={colorClass} size={24} />
                </div>
            </div>
            {subtitle && <p className="text-sm text-slate-500 font-medium">{subtitle}</p>}
        </motion.div>
    );
}

export default function Dashboard({ sessionData }) {
    const [data, setData] = useState(null);
    const [explain, setExplain] = useState(null);
    const [customers, setCustomers] = useState([]);
    const [loading, setLoading] = useState(true);

    // ROI State
    const [retentionSuccess, setRetentionSuccess] = useState(50);

    const dashboardRef = useRef(null);
    const sessionId = sessionData.session_id;

    useEffect(() => {
        async function fetchDashboardData() {
            try {
                const [dashRes, explainRes, custRes] = await Promise.all([
                    axios.get(`${API_BASE_URL}/api/dashboard/${sessionId}`),
                    axios.get(`${API_BASE_URL}/api/explain/${sessionId}`),
                    axios.get(`${API_BASE_URL}/api/customers/${sessionId}`)
                ]);
                setData(dashRes.data);
                setExplain(explainRes.data);
                setCustomers(custRes.data.customers || []);
            } catch (err) {
                console.error("Failed to fetch dashboard intelligence", err);
            } finally {
                setLoading(false);
            }
        }
        fetchDashboardData();
    }, [sessionId]);

    const exportPDF = () => {
        const input = dashboardRef.current;
        html2canvas(input, { scale: 2, backgroundColor: '#0a0a0f', useCORS: true }).then((canvas) => {
            const imgData = canvas.toDataURL('image/png');
            const pdf = new jsPDF('p', 'mm', 'a4');
            const pdfWidth = pdf.internal.pageSize.getWidth();
            const pdfHeight = (canvas.height * pdfWidth) / canvas.width;
            pdf.addImage(imgData, 'PNG', 0, 0, pdfWidth, pdfHeight);
            pdf.save('Executive_Churn_Summary.pdf');
        });
    };

    const exportCSV = () => {
        if (!customers.length) return;
        const highRisk = customers.filter(c => c.Risk_Level === 'High');
        const headers = Object.keys(highRisk[0]).join(',');
        const rows = highRisk.map(obj => Object.values(obj).map(v => `"${v}"`).join(',')).join('\n');
        const blob = new Blob([headers + '\n' + rows], { type: 'text/csv' });
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'High_Risk_Customers.csv';
        a.click();
    };

    if (loading || !data) {
        return (
            <div className="flex flex-col items-center justify-center min-h-screen">
                <div className="w-16 h-16 border-4 border-primary border-t-transparent rounded-full animate-spin mb-4"></div>
                <h2 className="text-xl font-bold text-slate-300">Compiling Enterprise Intelligence...</h2>
                <p className="text-slate-500">Generating SHAP Explanations & Cohorts</p>
            </div>
        );
    }

    const kpis = data.kpis;
    const metrics = data.model_metrics;
    const biz = data.business_metrics;

    // Format SHAP Data
    const shapData = explain?.global_importance ? Object.entries(explain.global_importance).map(([name, value]) => ({
        name: name.replace('Feature_', 'F').replace('Contract Type', 'Contract').substring(0, 15),
        importance: value
    })) : [];

    const formatCurrency = (val) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 }).format(val);
    const potentialRecovery = kpis.high_risk_revenue * (retentionSuccess / 100);

    return (
        <div className="p-4 md:p-8 max-w-[1600px] mx-auto" ref={dashboardRef}>
            {/* Header */}
            <div className="flex flex-col md:flex-row justify-between items-start md:items-center mb-8 gap-4">
                <div>
                    <h1 className="text-3xl font-extrabold text-white tracking-tight flex items-center">
                        <Activity className="text-primary mr-3" size={32} />
                        Board-Level Analytics
                    </h1>
                    <p className="text-slate-400 mt-1">Real-time XGBoost Predictions • Session ID: {sessionId.substring(0, 8)}</p>
                </div>
                <div className="flex gap-3">
                    <button onClick={exportCSV} className="btn-glass px-4 py-2 flex items-center bg-slate-800/50 hover:bg-slate-700/50 rounded-lg text-sm font-bold text-white transition-colors border border-slate-700">
                        <Download size={16} className="mr-2 text-primary" /> High-Risk CSV
                    </button>
                    <button onClick={exportPDF} className="btn-glass px-4 py-2 flex items-center bg-danger/10 hover:bg-danger/20 rounded-lg text-sm font-bold text-danger transition-colors border border-danger/20">
                        <FileText size={16} className="mr-2" /> Exec PDF
                    </button>
                </div>
            </div>

            {/* KPIs */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
                <StatCard delay={0.1} title="Total Analysis Base" value={kpis.total_customers.toLocaleString()} subtitle="100% Processed" icon={Users} colorClass="text-slate-100" />
                <StatCard delay={0.2} title="Avg Churn Rate" value={`${(kpis.churn_rate * 100).toFixed(1)}%`} subtitle="Portfolio Risk" icon={TrendingDown} colorClass="text-warning" />
                <StatCard delay={0.3} title="Total Rev at Risk" value={formatCurrency(kpis.total_revenue_at_risk)} subtitle={`High Priority: ${formatCurrency(kpis.high_risk_revenue)}`} icon={DollarSign} colorClass="text-danger" />
                <StatCard delay={0.4} title="Critical Targets" value={kpis.high_risk_count.toLocaleString()} subtitle="Requires Immediate Action" icon={AlertTriangle} colorClass="text-danger" />
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-8">
                {/* SHAP Explainability */}
                <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} className="lg:col-span-2 glass-card p-6">
                    <h3 className="text-lg font-bold text-white mb-1 flex items-center"><Target size={20} className="text-primary mr-2" /> Global Churn Drivers (SHAP)</h3>
                    <p className="text-sm text-slate-400 mb-6">XGBoost TreeExplainer highlights the mathematical weight of top lifecycle factors impacting churn probabilities across the cohort.</p>
                    <div className="h-[280px] w-full">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={shapData} layout="vertical" margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
                                <YAxis type="category" dataKey="name" stroke="#94a3b8" fontSize={12} tickLine={false} axisLine={false} />
                                <XAxis type="number" stroke="#94a3b8" fontSize={12} tickFormatter={(v) => v.toFixed(2)} />
                                <Tooltip cursor={{ fill: 'rgba(255,255,255,0.05)' }} contentStyle={{ backgroundColor: '#1e293b', borderColor: '#334155', borderRadius: '8px', color: '#fff' }} />
                                <Bar dataKey="importance" fill="#3b82f6" radius={[0, 4, 4, 0]} barSize={16}>
                                    {shapData.map((entry, index) => (
                                        <Cell key={`cell-${index}`} fill={index < 3 ? '#ef4444' : '#3b82f6'} />
                                    ))}
                                </Bar>
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </motion.div>

                {/* Business Impact UI */}
                <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} transition={{ delay: 0.2 }} className="glass-card p-6 flex flex-col justify-between">
                    <div>
                        <h3 className="text-lg font-bold text-white mb-1">Retention ROI Simulator</h3>
                        <p className="text-sm text-slate-400 mb-6">Model recovery projections</p>

                        <div className="text-center mb-6">
                            <h2 className="text-4xl font-black text-success mb-1">{formatCurrency(potentialRecovery)}</h2>
                            <span className="text-xs font-bold uppercase tracking-widest text-success bg-success/10 px-3 py-1 rounded-full border border-success/20">Projected Saved</span>
                        </div>

                        <div className="mb-2 flex justify-between text-sm font-bold text-slate-300">
                            <span>Target Success Rate</span>
                            <span className="text-primary">{retentionSuccess}%</span>
                        </div>
                        <input
                            type="range"
                            min="0" max="100"
                            value={retentionSuccess}
                            onChange={(e) => setRetentionSuccess(e.target.value)}
                            className="w-full h-2 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-primary mb-6"
                        />
                    </div>

                    <div className="grid grid-cols-2 gap-4 pt-4 border-t border-slate-800">
                        <div>
                            <p className="text-xs text-slate-500 font-bold uppercase mb-1">Est. CLV</p>
                            <p className="text-lg font-bold text-slate-200">{formatCurrency(biz.avg_customer_ltv)}</p>
                        </div>
                        <div>
                            <p className="text-xs text-slate-500 font-bold uppercase mb-1">Assumed CAC</p>
                            <p className="text-lg font-bold text-slate-200">{formatCurrency(biz.est_cac)}</p>
                        </div>
                    </div>
                </motion.div>
            </div>

            {/* Model Metrics & High Risk Table */}
            <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
                <div className="lg:col-span-1 glass-card p-6">
                    <h3 className="text-lg font-bold text-white mb-4">Model Reliability</h3>
                    {metrics ? (
                        <div className="space-y-4">
                            <div className="flex justify-between items-center p-3 bg-slate-800/50 rounded-lg border border-slate-700/50">
                                <span className="text-sm text-slate-400 font-medium">ROC-AUC</span>
                                <span className="font-bold text-primary">{(metrics.roc_auc).toFixed(3)}</span>
                            </div>
                            <div className="flex justify-between items-center p-3 bg-slate-800/50 rounded-lg border border-slate-700/50">
                                <span className="text-sm text-slate-400 font-medium">F1 Score</span>
                                <span className="font-bold text-white">{(metrics.f1).toFixed(3)}</span>
                            </div>
                            <div className="flex justify-between items-center p-3 bg-slate-800/50 rounded-lg border border-slate-700/50">
                                <span className="text-sm text-slate-400 font-medium">Precision</span>
                                <span className="font-bold text-white">{(metrics.precision).toFixed(3)}</span>
                            </div>
                            <div className="flex justify-between items-center p-3 bg-slate-800/50 rounded-lg border border-slate-700/50">
                                <span className="text-sm text-slate-400 font-medium">Recall</span>
                                <span className="font-bold text-white">{(metrics.recall).toFixed(3)}</span>
                            </div>
                        </div>
                    ) : (
                        <p className="text-sm text-slate-500 italic">No historical labels provided to evaluate performance.</p>
                    )}
                </div>

                <div className="lg:col-span-3 glass-card flex flex-col overflow-hidden">
                    <div className="p-4 border-b border-slate-800 flex justify-between items-center bg-slate-900/50">
                        <h3 className="text-md font-bold text-white">Critical Retention Targets</h3>
                        <span className="text-xs bg-danger/20 text-danger border border-danger/30 px-2 py-1 rounded-md font-bold uppercase">Attention Required</span>
                    </div>
                    <div className="overflow-x-auto flex-1 h-[300px] overflow-y-auto custom-scrollbar">
                        <table className="w-full text-sm text-left text-slate-300">
                            <thead className="text-xs text-slate-400 uppercase bg-slate-900/80 sticky top-0 z-10">
                                <tr>
                                    <th className="px-6 py-4 font-bold tracking-wider">Customer ID</th>
                                    <th className="px-6 py-4 font-bold tracking-wider">Risk %</th>
                                    <th className="px-6 py-4 font-bold tracking-wider">Rev at Risk</th>
                                    <th className="px-6 py-4 font-bold tracking-wider">Tenure</th>
                                    <th className="px-6 py-4 font-bold tracking-wider">AI Recommended Action</th>
                                </tr>
                            </thead>
                            <tbody>
                                {customers.slice(0, 50).map((c, i) => (
                                    <tr key={i} className={`border-b border-slate-800/50 hover:bg-slate-800/30 transition-colors ${c.Risk_Level === 'High' ? 'bg-danger/5' : ''}`}>
                                        <td className="px-6 py-4 font-medium text-white">{c.CustomerID}</td>
                                        <td className="px-6 py-4">
                                            <span className={`font-bold ${c.Risk_Level === 'High' ? 'text-danger' : c.Risk_Level === 'Medium' ? 'text-warning' : 'text-success'}`}>
                                                {(c.Churn_Probability * 100).toFixed(1)}%
                                            </span>
                                        </td>
                                        <td className="px-6 py-4 font-mono font-medium">{formatCurrency(c.Revenue_at_Risk)}</td>
                                        <td className="px-6 py-4 text-slate-400">{c.tenure}m</td>
                                        <td className="px-6 py-4 text-primary font-medium">{c.Suggested_Action}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>
    );
}
