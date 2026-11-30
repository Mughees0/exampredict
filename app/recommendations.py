def generate_recommendations(student):
    """Generate rule-based academic support suggestions."""

    recommendations = []

    if student["study_hours_per_day"] < 3:
        recommendations.append(
            "Consider establishing a consistent "
            "daily study routine."
        )

    if student["attendance_percentage"] < 75:
        recommendations.append(
            "Review missed lessons and consider "
            "improving class attendance."
        )

    if student["sleep_hours"] < 7:
        recommendations.append(
            "Consider maintaining a consistent "
            "and sufficient sleep schedule."
        )

    if student["time_management_score"] < 5:
        recommendations.append(
            "Use a weekly study planner to organize "
            "assignments and revision sessions."
        )

    if student["motivation_level"] < 5:
        recommendations.append(
            "Break academic objectives into smaller, "
            "achievable goals."
        )

    if student["access_to_tutoring"] == "No":
        recommendations.append(
            "Consider available tutoring or "
            "academic support services."
        )

    if student["study_environment"] in ("Dorm", "Cafe"):
        recommendations.append(
            "Consider whether a quieter study "
            "environment would help concentration."
        )

    stress = student.get("stress_level")

    if stress is not None and stress >= 8:
        recommendations.append(
            "Consider discussing academic workload "
            "with a trusted instructor or support service."
        )

    if not recommendations:
        recommendations.append(
            "Maintain effective study habits and "
            "regularly review academic progress."
        )

    return recommendations