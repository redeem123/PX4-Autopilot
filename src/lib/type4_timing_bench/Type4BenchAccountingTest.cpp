/****************************************************************************
 *
 *   Copyright (c) 2026 PX4 Development Team. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in
 *    the documentation and/or other materials provided with the
 *    distribution.
 * 3. Neither the name PX4 nor the names of its contributors may be used
 *    to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 * FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 * COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 * BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
 * OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
 * AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
 * THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
 * DAMAGE.
 *
 ****************************************************************************/

#include <gtest/gtest.h>

#include "Type4BenchAccounting.hpp"

#include <limits>

using type4_bench_accounting::missedFixedDeadline;
using type4_bench_accounting::overlappedNextPublication;
using type4_bench_accounting::skippedPublications;

TEST(Type4BenchAccountingTest, CountsPublicationGenerationsInsteadOfTimestampIntervals)
{
	EXPECT_EQ(skippedPublications(100, 101), 0u);
	EXPECT_EQ(skippedPublications(100, 102), 1u);
	EXPECT_EQ(skippedPublications(100, 105), 4u);
}

TEST(Type4BenchAccountingTest, CountsGenerationWrapAround)
{
	constexpr unsigned Maximum = std::numeric_limits<unsigned>::max();
	EXPECT_EQ(skippedPublications(Maximum, 0), 0u);
	EXPECT_EQ(skippedPublications(Maximum - 1, 1), 2u);
}

TEST(Type4BenchAccountingTest, SeparatesFixedDeadlineFromPublicationOverlap)
{
	constexpr uint64_t SampleTimestamp = 1000000;
	constexpr uint64_t CompletionTimestamp = 1001400;
	constexpr uint64_t NextPublicationTimestamp = 1001700;

	EXPECT_TRUE(missedFixedDeadline(SampleTimestamp, CompletionTimestamp, 1250));
	EXPECT_FALSE(overlappedNextPublication(CompletionTimestamp, NextPublicationTimestamp));
	EXPECT_FALSE(missedFixedDeadline(SampleTimestamp, CompletionTimestamp, 1500));
}

TEST(Type4BenchAccountingTest, DetectsActualPublicationOverlap)
{
	EXPECT_FALSE(overlappedNextPublication(1500, 1500));
	EXPECT_TRUE(overlappedNextPublication(1501, 1500));
}
