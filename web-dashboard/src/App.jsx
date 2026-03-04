import React, { useState, useEffect } from 'react';
import {
  BarChart, Bar, PieChart, Pie, Cell, ResponsiveContainer,
  XAxis, YAxis, Tooltip, Legend, CartesianGrid, LineChart, Line
} from 'recharts';
import { Users, UserX, AlertTriangle, TrendingDown, DollarSign } from 'lucide-react';

// Color Palette for Dashboard
const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899'];
const RISK_COLORS = { 'High': '#ef4444', 'Medium': '#f59e0b', 'Low': '#10b981' };
const CHURN_COLORS = { 'Yes': '#ef4444', 'No': '#3b82f6' };

export default function Dashboard() {
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch('/churn_data.json')
      .then(res => res.json())
      .then(data => {
        setData(data);
        setLoading(false);
      })
      .catch(err => console.error("Error loading data:", err));
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-slate-50">
        <div className="text-xl font-semibold text-slate-600 animate-pulse">Loading Intelligence Data...</div>
      </div>
    );
  }

  // Calculate Metrics
  const totalCustomers = data.length;
  const activeCustomers = data.filter(d => d.Churn === 'No').length;
  const churnedCustomers = data.filter(d => d.Churn === 'Yes').length;
  const churnRate = (churnedCustomers / totalCustomers * 100).toFixed(1);

  const highRiskCustomers = data.filter(d => d['Risk Band'] === 'High');
  const revenueAtRisk = highRiskCustomers.reduce((sum, d) => sum + (d['Revenue Loss'] || 0), 0);

  // Data for Charts
  // 1. Churn by Contract
  const contractStats = data.reduce((acc, curr) => {
    const contract = curr['Contract Type'];
    if (!acc[contract]) acc[contract] = { name: contract, Retained: 0, Churned: 0 };
    curr.Churn === 'Yes' ? acc[contract].Churned++ : acc[contract].Retained++;
    return acc;
  }, {});
  const contractChartData = Object.values(contractStats);

  // 2. Revenue Risk by Band
  const riskStats = data.reduce((acc, curr) => {
    const band = curr['Risk Band'];
    if (!acc[band]) acc[band] = { name: band, value: 0 };
    acc[band].value += (curr['Revenue Loss'] || 0);
    return acc;
  }, {});
  const riskPieData = Object.values(riskStats).sort((a, b) => b.value - a.value);

  // 3. Avg Churn Probability by Internet Service
  const internetStats = data.reduce((acc, curr) => {
    const service = curr['Internet Service'];
    if (!acc[service]) acc[service] = { name: service, sumProb: 0, count: 0 };
    acc[service].sumProb += curr['Churn Probability'];
    acc[service].count++;
    return acc;
  }, {});
  const internetChartData = Object.values(internetStats).map(d => ({
    name: d.name,
    'Avg Risk %': Number(((d.sumProb / d.count) * 100).toFixed(1))
  }));

  // Helper Components
  const MetricCard = ({ title, value, icon: Icon, subtext, colorClass }) => (
    <div className="bg-white rounded-xl shadow-sm p-6 border border-slate-100 flex items-start space-x-4">
      <div className={`p-3 rounded-lg ${colorClass} bg-opacity-10 mt-1`}>
        <Icon className={`w-6 h-6 ${colorClass.replace('bg-', 'text-')}`} />
      </div>
      <div>
        <h3 className="text-sm font-medium text-slate-500 mb-1">{title}</h3>
        <p className="text-2xl font-bold text-slate-800">{value}</p>
        {subtext && <p className="text-xs text-slate-400 mt-1">{subtext}</p>}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-slate-50 p-8 font-sans">
      <div className="max-w-7xl mx-auto space-y-8">

        {/* Header */}
        <div>
          <h1 className="text-3xl font-bold text-slate-900 tracking-tight">Customer Intelligence</h1>
          <p className="text-slate-500 mt-2 text-sm max-w-2xl">
            AI-driven insights to predict customer attrition and quantify revenue impact.
          </p>
        </div>

        {/* Top Metrics Row */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4">
          <MetricCard
            title="Total Customers"
            value={totalCustomers.toLocaleString()}
            icon={Users}
            colorClass="bg-blue-500"
          />
          <MetricCard
            title="Active Base"
            value={activeCustomers.toLocaleString()}
            icon={UserX}
            colorClass="bg-emerald-500"
          />
          <MetricCard
            title="Churn Rate"
            value={`${churnRate}%`}
            icon={TrendingDown}
            colorClass="bg-rose-500"
            subtext={`${churnedCustomers.toLocaleString()} lost`}
          />
          <MetricCard
            title="Rev at Risk (High)"
            value={`$${Math.round(revenueAtRisk).toLocaleString()}`}
            icon={DollarSign}
            colorClass="bg-amber-500"
          />
          <MetricCard
            title="High-Risk Accounts"
            value={highRiskCustomers.length.toLocaleString()}
            icon={AlertTriangle}
            colorClass="bg-red-500"
            subtext="Require immediate action"
          />
        </div>

        {/* Charts Row */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

          {/* Chart 1: Churn by Contract */}
          <div className="bg-white rounded-xl shadow-sm p-6 border border-slate-100 lg:col-span-2">
            <h3 className="text-base font-semibold text-slate-800 mb-6">Customer Status by Contract Type</h3>
            <div style={{ width: '100%', height: 350 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={contractChartData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
                  <XAxis dataKey="name" axisLine={false} tickLine={false} />
                  <YAxis axisLine={false} tickLine={false} />
                  <Tooltip
                    cursor={{ fill: '#f8fafc' }}
                    contentStyle={{ borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)' }}
                  />
                  <Legend iconType="circle" />
                  <Bar dataKey="Retained" stackId="a" fill={CHURN_COLORS['No']} radius={[0, 0, 4, 4]} />
                  <Bar dataKey="Churned" stackId="a" fill={CHURN_COLORS['Yes']} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Chart 2: Revenue Risk Pie */}
          <div className="bg-white rounded-xl shadow-sm p-6 border border-slate-100">
            <h3 className="text-base font-semibold text-slate-800 mb-6">Revenue at Risk Distribution</h3>
            <div style={{ width: '100%', height: 350 }}>
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={riskPieData}
                    cx="50%"
                    cy="50%"
                    innerRadius={60}
                    outerRadius={80}
                    paddingAngle={5}
                    dataKey="value"
                  >
                    {riskPieData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={RISK_COLORS[entry.name]} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(value) => `$${Math.round(value).toLocaleString()}`}
                    contentStyle={{ borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)' }}
                  />
                  <Legend iconType="circle" verticalAlign="bottom" height={36} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>

        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Chart 3: Avg Risk by Internet Service */}
          <div className="bg-white rounded-xl shadow-sm p-6 border border-slate-100">
            <h3 className="text-base font-semibold text-slate-800 mb-6">Avg Churn Risk by Internet Type</h3>
            <div style={{ width: '100%', height: 350 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={internetChartData} layout="vertical" margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} stroke="#e2e8f0" />
                  <XAxis type="number" axisLine={false} tickLine={false} domain={[0, 100]} />
                  <YAxis dataKey="name" type="category" axisLine={false} tickLine={false} width={80} />
                  <Tooltip cursor={{ fill: '#f8fafc' }} />
                  <Bar dataKey="Avg Risk %" fill="#8b5cf6" radius={[0, 4, 4, 0]} barSize={30} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* High Risk Table */}
          <div className="bg-white rounded-xl shadow-sm border border-slate-100 lg:col-span-2 overflow-hidden flex flex-col">
            <div className="p-6 border-b border-slate-100 flex justify-between items-center">
              <h3 className="text-base font-semibold text-slate-800">Critical Retention Targets</h3>
              <span className="text-xs font-semibold px-3 py-1 bg-red-100 text-red-700 rounded-full">High Priority</span>
            </div>
            <div className="overflow-x-auto flex-1 h-64">
              <table className="min-w-full text-left text-sm whitespace-nowrap">
                <thead className="bg-slate-50 sticky top-0 text-slate-500 font-medium">
                  <tr>
                    <th className="px-6 py-3">Customer ID</th>
                    <th className="px-6 py-3">Risk %</th>
                    <th className="px-6 py-3">Rev at Risk</th>
                    <th className="px-6 py-3">Suggested Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {highRiskCustomers.slice(0, 15).map((customer, idx) => (
                    <tr key={idx} className="hover:bg-slate-50 transition-colors">
                      <td className="px-6 py-3 font-medium text-slate-700">{customer.CustomerID}</td>
                      <td className="px-6 py-3">
                        <span className="text-red-600 font-semibold">{(customer['Churn Probability'] * 100).toFixed(1)}%</span>
                      </td>
                      <td className="px-6 py-3 font-medium text-slate-800">${customer['Revenue Loss'].toFixed(2)}</td>
                      <td className="px-6 py-3 text-slate-600 truncate max-w-xs" title={customer['Retention Recommendation']}>
                        {customer['Retention Recommendation']}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}
