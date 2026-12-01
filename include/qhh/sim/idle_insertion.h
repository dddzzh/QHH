#pragma once
#include <set>
#include <vector>
#include <algorithm>
#include "../model/types.h"
#include <limits>

namespace qhh {

    struct ServerTaskRecord {
        JobId job_id = 0;
        Time start = 0.0;
        Time end = 0.0;
    };

    class ServerTimeline {
    public:
        // 边界点集合：0, +inf 初始表示 [0, +inf) 全空
        std::set<Time> idle_points;
        std::vector<ServerTaskRecord> record;

        ServerTimeline() { reset(); }

        void reset() {
            record.clear();
            idle_points.clear();
            idle_points.insert(0.0);
            idle_points.insert(std::numeric_limits<Time>::infinity());
        }


        Time find_idle_slot(Time duration, Time earliest_start) const {
            if (idle_points.size() < 2) return earliest_start;

            auto it = idle_points.begin();
            while (it != idle_points.end()) {
                Time start = *it; ++it;
                if (it == idle_points.end()) break;
                Time end = *it; ++it;

                const Time slot_start = (start > earliest_start) ? start : earliest_start;
                if (end - slot_start >= duration) return slot_start;
            }


            if (idle_points.empty()) return earliest_start;
            auto rit = idle_points.rbegin();  
            if (rit != idle_points.rend()) ++rit;
            const Time last_finite = (rit != idle_points.rend()) ? *rit : 0.0;
            return (last_finite > earliest_start) ? last_finite : earliest_start;
        }

        void update_idle_slot(Time start, Time end) {
            toggle_point(start);
            toggle_point(end);
        }

        // 带任务ID的更新（记录哪个任务占用了这个槽位）
        void update_idle_slot(Time start, Time end, JobId job_id) {
            toggle_point(start);
            toggle_point(end);
            record.push_back({job_id, start, end});
        }

    private:
        void toggle_point(Time t) {
            auto it = idle_points.find(t);
            if (it != idle_points.end()) idle_points.erase(it);
            else idle_points.insert(t);
        }
    };

    /**
     * 管理所有VM的时间线，并提供全局重排功能
     */
    class TimelineManager {
    public:
        std::vector<ServerTimeline> timelines;

        void init(size_t num_servers) {
            timelines.assign(num_servers, ServerTimeline{});
        }

        void reset() {
            for (auto& tl : timelines) {
                tl.reset();
            }
        }

        ServerTimeline& operator[](size_t server_id) {
            return timelines[server_id];
        }

        const ServerTimeline& operator[](size_t server_id) const {
            return timelines[server_id];
        }

        /**
         * 根据实际执行时间重排 task_order
         * 收集所有VM上的任务记录，按 start_time 排序
         *
         * @param task_order 原始任务顺序（会被修改）
         */
        void reorder_task_order_by_start_time(std::vector<JobId>& task_order) const {
            // 收集所有任务的 (start_time, job_id)
            std::vector<std::pair<Time, JobId>> all_tasks;
            all_tasks.reserve(task_order.size());

            for (const auto& tl : timelines) {
                for (const auto& rec : tl.record) {
                    all_tasks.emplace_back(rec.start, rec.job_id);
                }
            }


            std::sort(all_tasks.begin(), all_tasks.end(),
                [](const auto& a, const auto& b) {
                    return a.first < b.first;
                });

            // 更新 task_order
            task_order.clear();
            task_order.reserve(all_tasks.size());
            for (const auto& p : all_tasks) {
                task_order.push_back(p.second);
            }
        }


        template<typename TimingArray, typename GetStartTime>
        static void reorder_by_timing(
            std::vector<JobId>& task_order,
            const TimingArray& timing,
            GetStartTime get_start_time
        ) {
            // 保存原始位置作为 tie-breaker
            std::vector<size_t> original_pos(task_order.size(), 0);
            for (size_t i = 0; i < task_order.size(); ++i) {
                if (static_cast<size_t>(task_order[i]) < original_pos.size()) {
                    original_pos[task_order[i]] = i;
                }
            }

            std::sort(task_order.begin(), task_order.end(),
                [&timing, &original_pos, &get_start_time](JobId a, JobId b) {
                    const Time st_a = get_start_time(timing[a]);
                    const Time st_b = get_start_time(timing[b]);
                    constexpr double eps = 1e-9;
                    if (std::abs(st_a - st_b) > eps) {
                        return st_a < st_b;
                    }

                    return original_pos[a] < original_pos[b];
                });
        }
    };


    template<typename TaskTiming>
    void reorder_task_order_by_start_time(
        std::vector<JobId>& task_order,
        const std::vector<TaskTiming>& timing
    ) {
        if (task_order.empty()) return;

        // 保存原始位置
        std::vector<size_t> original_pos(timing.size(), 0);
        for (size_t i = 0; i < task_order.size(); ++i) {
            original_pos[task_order[i]] = i;
        }

        std::sort(task_order.begin(), task_order.end(),
            [&timing, &original_pos](JobId a, JobId b) {
                const Time st_a = timing[a].start_time;
                const Time st_b = timing[b].start_time;
                constexpr double eps = 1e-9;
                if (std::abs(st_a - st_b) > eps) {
                    return st_a < st_b;
                }
                return original_pos[a] < original_pos[b];
            });
    }

} // namespace qhh
