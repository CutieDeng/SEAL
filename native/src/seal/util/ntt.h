// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include "seal/memorymanager.h"
#include "seal/modulus.h"
#include "seal/util/defines.h"
#include "seal/util/dwthandler.h"
#include "seal/util/iterator.h"
#include "seal/util/pointer.h"
#include "seal/util/uintarithsmallmod.h"
#include "seal/util/uintcore.h"
#include <stdexcept>
#if defined(_M_ARM64)
#include <arm64_neon.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace seal
{
    namespace util
    {
        template <>
        class Arithmetic<std::uint64_t, MultiplyUIntModOperand, MultiplyUIntModOperand>
        {
        public:
            Arithmetic()
            {}

            Arithmetic(const Modulus &modulus) : modulus_(modulus), two_times_modulus_(modulus.value() << 1)
            {}

            inline std::uint64_t add(const std::uint64_t &a, const std::uint64_t &b) const
            {
                return a + b;
            }

            inline std::uint64_t sub(const std::uint64_t &a, const std::uint64_t &b) const
            {
                return a + two_times_modulus_ - b;
            }

            inline std::uint64_t mul_root(const std::uint64_t &a, const MultiplyUIntModOperand &r) const
            {
                return multiply_uint_mod_lazy(a, r, modulus_);
            }

            inline std::uint64_t mul_scalar(const std::uint64_t &a, const MultiplyUIntModOperand &s) const
            {
                return multiply_uint_mod_lazy(a, s, modulus_);
            }

            inline MultiplyUIntModOperand mul_root_scalar(
                const MultiplyUIntModOperand &r, const MultiplyUIntModOperand &s) const
            {
                MultiplyUIntModOperand result;
                result.set(multiply_uint_mod(r.operand, s, modulus_), modulus_);
                return result;
            }

            inline std::uint64_t guard(const std::uint64_t &a) const
            {
                return SEAL_COND_SELECT(a >= two_times_modulus_, a - two_times_modulus_, a);
            }

            inline std::uint64_t two_times_modulus() const
            {
                return two_times_modulus_;
            }

        private:
            Modulus modulus_;

            std::uint64_t two_times_modulus_;
        };

        template <>
        inline void DWTHandler<std::uint64_t, MultiplyUIntModOperand, MultiplyUIntModOperand>::transform_to_rev(
            std::uint64_t *values, int log_n, const MultiplyUIntModOperand *roots, const MultiplyUIntModOperand *scalar)
            const
        {
#if SEAL_COMPILER == SEAL_COMPILER_MSVC
            std::uint64_t *__restrict values_ptr = values;
            const MultiplyUIntModOperand *__restrict roots_ptr = roots;
#else
            std::uint64_t *__restrict__ values_ptr = values;
            const MultiplyUIntModOperand *__restrict__ roots_ptr = roots;
#endif
#if (SEAL_COMPILER == SEAL_COMPILER_CLANG) || (SEAL_COMPILER == SEAL_COMPILER_GCC)
            values_ptr = static_cast<std::uint64_t *>(__builtin_assume_aligned(values_ptr, alignof(std::uint64_t)));
            roots_ptr = static_cast<const MultiplyUIntModOperand *>(
                __builtin_assume_aligned(roots_ptr, alignof(MultiplyUIntModOperand)));
#endif

            size_t n = size_t(1) << log_n;
            MultiplyUIntModOperand r;
            std::uint64_t u;
            std::uint64_t v;
            std::uint64_t *x = nullptr;
            std::uint64_t *y = nullptr;
            std::uint64_t two_times_modulus = arithmetic_.two_times_modulus();
#if defined(__aarch64__) || defined(_M_ARM64)
            const uint64x2_t two_times_modulus_vec = vdupq_n_u64(two_times_modulus);
#endif
            size_t gap = n >> 1;
            size_t m = 1;

            for (; m < (n >> 1); m <<= 1)
            {
                size_t offset = 0;
                if (gap < 4)
                {
                    for (size_t i = 0; i < m; i++)
                    {
                        r = *++roots_ptr;
                        x = values_ptr + offset;
                        y = x + gap;
#if defined(__aarch64__) || defined(_M_ARM64)
                        size_t j = 0;
                        for (; (j + 1) < gap; j += 2)
                        {
                            uint64x2_t x_vec = vld1q_u64(x);
                            uint64_t v0 = arithmetic_.mul_root(y[0], r);
                            uint64_t v1 = arithmetic_.mul_root(y[1], r);
                            uint64x2_t v_vec = vsetq_lane_u64(v1, vdupq_n_u64(v0), 1);
                            uint64x2_t mask = vcgeq_u64(x_vec, two_times_modulus_vec);
                            uint64x2_t u_vec = vbslq_u64(mask, vsubq_u64(x_vec, two_times_modulus_vec), x_vec);
                            uint64x2_t x_out = vaddq_u64(u_vec, v_vec);
                            uint64x2_t y_out = vsubq_u64(vaddq_u64(u_vec, two_times_modulus_vec), v_vec);
                            vst1q_u64(x, x_out);
                            vst1q_u64(y, y_out);
                            x += 2;
                            y += 2;
                        }
                        for (; j < gap; j++)
                        {
                            u = arithmetic_.guard(*x);
                            v = arithmetic_.mul_root(*y, r);
                            *x++ = arithmetic_.add(u, v);
                            *y++ = arithmetic_.sub(u, v);
                        }
#else
#if SEAL_COMPILER == SEAL_COMPILER_CLANG
#pragma clang loop unroll_count(4)
#elif SEAL_COMPILER == SEAL_COMPILER_GCC
#pragma GCC unroll 4
#endif
                        for (size_t j = 0; j < gap; j++)
                        {
                            u = arithmetic_.guard(*x);
                            v = arithmetic_.mul_root(*y, r);
                            *x++ = arithmetic_.add(u, v);
                            *y++ = arithmetic_.sub(u, v);
                        }
#endif
                        offset += (gap << 1);
                    }
                }
                else
                {
                    for (size_t i = 0; i < m; i++)
                    {
                        r = *++roots_ptr;
                        x = values_ptr + offset;
                        y = x + gap;
#if defined(__aarch64__) || defined(_M_ARM64)
                        for (size_t j = 0; j < gap; j += 4)
                        {
                            uint64x2_t x_vec0 = vld1q_u64(x);
                            uint64x2_t x_vec1 = vld1q_u64(x + 2);
                            uint64_t v0 = arithmetic_.mul_root(y[0], r);
                            uint64_t v1 = arithmetic_.mul_root(y[1], r);
                            uint64_t v2 = arithmetic_.mul_root(y[2], r);
                            uint64_t v3 = arithmetic_.mul_root(y[3], r);
                            uint64x2_t v_vec0 = vsetq_lane_u64(v1, vdupq_n_u64(v0), 1);
                            uint64x2_t v_vec1 = vsetq_lane_u64(v3, vdupq_n_u64(v2), 1);
                            uint64x2_t mask0 = vcgeq_u64(x_vec0, two_times_modulus_vec);
                            uint64x2_t mask1 = vcgeq_u64(x_vec1, two_times_modulus_vec);
                            uint64x2_t u_vec0 = vbslq_u64(mask0, vsubq_u64(x_vec0, two_times_modulus_vec), x_vec0);
                            uint64x2_t u_vec1 = vbslq_u64(mask1, vsubq_u64(x_vec1, two_times_modulus_vec), x_vec1);
                            uint64x2_t x_out0 = vaddq_u64(u_vec0, v_vec0);
                            uint64x2_t x_out1 = vaddq_u64(u_vec1, v_vec1);
                            uint64x2_t y_out0 = vsubq_u64(vaddq_u64(u_vec0, two_times_modulus_vec), v_vec0);
                            uint64x2_t y_out1 = vsubq_u64(vaddq_u64(u_vec1, two_times_modulus_vec), v_vec1);
                            vst1q_u64(x, x_out0);
                            vst1q_u64(x + 2, x_out1);
                            vst1q_u64(y, y_out0);
                            vst1q_u64(y + 2, y_out1);
                            x += 4;
                            y += 4;
                        }
#else
#if SEAL_COMPILER == SEAL_COMPILER_CLANG
#pragma clang loop unroll_count(4)
#elif SEAL_COMPILER == SEAL_COMPILER_GCC
#pragma GCC unroll 4
#endif
                        for (size_t j = 0; j < gap; j += 4)
                        {
                            u = arithmetic_.guard(*x);
                            v = arithmetic_.mul_root(*y, r);
                            *x++ = arithmetic_.add(u, v);
                            *y++ = arithmetic_.sub(u, v);

                            u = arithmetic_.guard(*x);
                            v = arithmetic_.mul_root(*y, r);
                            *x++ = arithmetic_.add(u, v);
                            *y++ = arithmetic_.sub(u, v);

                            u = arithmetic_.guard(*x);
                            v = arithmetic_.mul_root(*y, r);
                            *x++ = arithmetic_.add(u, v);
                            *y++ = arithmetic_.sub(u, v);

                            u = arithmetic_.guard(*x);
                            v = arithmetic_.mul_root(*y, r);
                            *x++ = arithmetic_.add(u, v);
                            *y++ = arithmetic_.sub(u, v);
                        }
#endif
                        offset += (gap << 1);
                    }
                }
                gap >>= 1;
            }

            if (scalar != nullptr)
            {
                MultiplyUIntModOperand scaled_r;
                for (size_t i = 0; i < m; i++)
                {
                    r = *++roots_ptr;
                    scaled_r = arithmetic_.mul_root_scalar(r, *scalar);
                    u = arithmetic_.mul_scalar(arithmetic_.guard(values_ptr[0]), *scalar);
                    v = arithmetic_.mul_root(values_ptr[1], scaled_r);
                    values_ptr[0] = arithmetic_.add(u, v);
                    values_ptr[1] = arithmetic_.sub(u, v);
                    values_ptr += 2;
                }
            }
            else
            {
                for (size_t i = 0; i < m; i++)
                {
                    r = *++roots_ptr;
                    u = arithmetic_.guard(values_ptr[0]);
                    v = arithmetic_.mul_root(values_ptr[1], r);
                    values_ptr[0] = arithmetic_.add(u, v);
                    values_ptr[1] = arithmetic_.sub(u, v);
                    values_ptr += 2;
                }
            }
        }

        class NTTTables
        {
            using ModArithLazy = Arithmetic<uint64_t, MultiplyUIntModOperand, MultiplyUIntModOperand>;
            using NTTHandler = DWTHandler<std::uint64_t, MultiplyUIntModOperand, MultiplyUIntModOperand>;

        public:
            NTTTables(NTTTables &&source) = default;

            NTTTables(NTTTables &copy)
                : pool_(copy.pool_), root_(copy.root_), coeff_count_power_(copy.coeff_count_power_),
                  coeff_count_(copy.coeff_count_), modulus_(copy.modulus_), inv_degree_modulo_(copy.inv_degree_modulo_)
            {
                root_powers_ = allocate<MultiplyUIntModOperand>(coeff_count_, pool_);
                inv_root_powers_ = allocate<MultiplyUIntModOperand>(coeff_count_, pool_);

                std::copy_n(copy.root_powers_.get(), coeff_count_, root_powers_.get());
                std::copy_n(copy.inv_root_powers_.get(), coeff_count_, inv_root_powers_.get());
            }

            NTTTables(int coeff_count_power, const Modulus &modulus, MemoryPoolHandle pool = MemoryManager::GetPool());

            SEAL_NODISCARD inline std::uint64_t get_root() const
            {
                return root_;
            }

            SEAL_NODISCARD inline const MultiplyUIntModOperand *get_from_root_powers() const
            {
                return root_powers_.get();
            }

            SEAL_NODISCARD inline const MultiplyUIntModOperand *get_from_inv_root_powers() const
            {
                return inv_root_powers_.get();
            }

            SEAL_NODISCARD inline MultiplyUIntModOperand get_from_root_powers(std::size_t index) const
            {
#ifdef SEAL_DEBUG
                if (index >= coeff_count_)
                {
                    throw std::out_of_range("index");
                }
#endif
                return root_powers_[index];
            }

            SEAL_NODISCARD inline MultiplyUIntModOperand get_from_inv_root_powers(std::size_t index) const
            {
#ifdef SEAL_DEBUG
                if (index >= coeff_count_)
                {
                    throw std::out_of_range("index");
                }
#endif
                return inv_root_powers_[index];
            }

            SEAL_NODISCARD inline const MultiplyUIntModOperand &inv_degree_modulo() const
            {
                return inv_degree_modulo_;
            }

            SEAL_NODISCARD inline const Modulus &modulus() const
            {
                return modulus_;
            }

            SEAL_NODISCARD inline int coeff_count_power() const
            {
                return coeff_count_power_;
            }

            SEAL_NODISCARD inline std::size_t coeff_count() const
            {
                return coeff_count_;
            }

            const NTTHandler &ntt_handler() const
            {
                return ntt_handler_;
            }

        private:
            NTTTables &operator=(const NTTTables &assign) = delete;

            NTTTables &operator=(NTTTables &&assign) = delete;

            void initialize(int coeff_count_power, const Modulus &modulus);

            MemoryPoolHandle pool_;

            std::uint64_t root_ = 0;

            std::uint64_t inv_root_ = 0;

            int coeff_count_power_ = 0;

            std::size_t coeff_count_ = 0;

            Modulus modulus_;

            // Inverse of coeff_count_ modulo modulus_.
            MultiplyUIntModOperand inv_degree_modulo_;

            // Holds 1~(n-1)-th powers of root_ in bit-reversed order, the 0-th power is left unset.
            Pointer<MultiplyUIntModOperand> root_powers_;

            // Holds 1~(n-1)-th powers of inv_root_ in scrambled order, the 0-th power is left unset.
            Pointer<MultiplyUIntModOperand> inv_root_powers_;

            ModArithLazy mod_arith_lazy_;

            NTTHandler ntt_handler_;
        };

        /**
        Allocate and construct an array of NTTTables each with different a modulus.

        @throws std::invalid_argument if modulus is empty, modulus does not support NTT, coeff_count_power is invalid,
        or pool is uninitialized.
        */
        void CreateNTTTables(
            int coeff_count_power, const std::vector<Modulus> &modulus, Pointer<NTTTables> &tables,
            MemoryPoolHandle pool);

        void ntt_negacyclic_harvey_lazy(CoeffIter operand, const NTTTables &tables);

        inline void ntt_negacyclic_harvey_lazy(
            RNSIter operand, std::size_t coeff_modulus_size, ConstNTTTablesIter tables)
        {
#ifdef SEAL_DEBUG
            if (!operand)
            {
                throw std::invalid_argument("operand");
            }
            if (!tables)
            {
                throw std::invalid_argument("tables");
            }
#endif
            SEAL_ITERATE(iter(operand, tables), coeff_modulus_size, [&](auto I) {
                ntt_negacyclic_harvey_lazy(get<0>(I), get<1>(I));
            });
        }

        inline void ntt_negacyclic_harvey_lazy(PolyIter operand, std::size_t size, ConstNTTTablesIter tables)
        {
#ifdef SEAL_DEBUG
            if (!operand)
            {
                throw std::invalid_argument("operand");
            }
            if (!tables)
            {
                throw std::invalid_argument("tables");
            }
#endif
            SEAL_ITERATE(
                operand, size, [&](auto I) { ntt_negacyclic_harvey_lazy(I, operand.coeff_modulus_size(), tables); });
        }

        void ntt_negacyclic_harvey(CoeffIter operand, const NTTTables &tables);

        inline void ntt_negacyclic_harvey(RNSIter operand, std::size_t coeff_modulus_size, ConstNTTTablesIter tables)
        {
#ifdef SEAL_DEBUG
            if (!operand)
            {
                throw std::invalid_argument("operand");
            }
            if (!tables)
            {
                throw std::invalid_argument("tables");
            }
#endif
            SEAL_ITERATE(iter(operand, tables), coeff_modulus_size, [&](auto I) {
                ntt_negacyclic_harvey(get<0>(I), get<1>(I));
            });
        }

        inline void ntt_negacyclic_harvey(PolyIter operand, std::size_t size, ConstNTTTablesIter tables)
        {
#ifdef SEAL_DEBUG
            if (!operand)
            {
                throw std::invalid_argument("operand");
            }
            if (!tables)
            {
                throw std::invalid_argument("tables");
            }
#endif
            SEAL_ITERATE(
                operand, size, [&](auto I) { ntt_negacyclic_harvey(I, operand.coeff_modulus_size(), tables); });
        }

        void inverse_ntt_negacyclic_harvey_lazy(CoeffIter operand, const NTTTables &tables);

        inline void inverse_ntt_negacyclic_harvey_lazy(
            RNSIter operand, std::size_t coeff_modulus_size, ConstNTTTablesIter tables)
        {
#ifdef SEAL_DEBUG
            if (!operand)
            {
                throw std::invalid_argument("operand");
            }
            if (!tables)
            {
                throw std::invalid_argument("tables");
            }
#endif
            SEAL_ITERATE(iter(operand, tables), coeff_modulus_size, [&](auto I) {
                inverse_ntt_negacyclic_harvey_lazy(get<0>(I), get<1>(I));
            });
        }

        inline void inverse_ntt_negacyclic_harvey_lazy(PolyIter operand, std::size_t size, ConstNTTTablesIter tables)
        {
#ifdef SEAL_DEBUG
            if (!operand)
            {
                throw std::invalid_argument("operand");
            }
            if (!tables)
            {
                throw std::invalid_argument("tables");
            }
#endif
            SEAL_ITERATE(operand, size, [&](auto I) {
                inverse_ntt_negacyclic_harvey_lazy(I, operand.coeff_modulus_size(), tables);
            });
        }

        void inverse_ntt_negacyclic_harvey(CoeffIter operand, const NTTTables &tables);

        inline void inverse_ntt_negacyclic_harvey(
            RNSIter operand, std::size_t coeff_modulus_size, ConstNTTTablesIter tables)
        {
#ifdef SEAL_DEBUG
            if (!operand)
            {
                throw std::invalid_argument("operand");
            }
            if (!tables)
            {
                throw std::invalid_argument("tables");
            }
#endif
            SEAL_ITERATE(iter(operand, tables), coeff_modulus_size, [&](auto I) {
                inverse_ntt_negacyclic_harvey(get<0>(I), get<1>(I));
            });
        }

        inline void inverse_ntt_negacyclic_harvey(PolyIter operand, std::size_t size, ConstNTTTablesIter tables)
        {
#ifdef SEAL_DEBUG
            if (!operand)
            {
                throw std::invalid_argument("operand");
            }
            if (!tables)
            {
                throw std::invalid_argument("tables");
            }
#endif
            SEAL_ITERATE(
                operand, size, [&](auto I) { inverse_ntt_negacyclic_harvey(I, operand.coeff_modulus_size(), tables); });
        }

        void ntt_negacyclic_harvey_new(CoeffIter operand, const NTTTables &tables);
        void inverse_ntt_negacyclic_harvey_new(CoeffIter operand, const NTTTables &tables);
    } // namespace util
} // namespace seal
