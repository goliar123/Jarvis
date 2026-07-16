def find_palindromic_substrings(s):
    def is_palindrome(sub):
        return sub == sub[::-1]

    n = len(s)
    palindromes = []

    for i in range(n):
        for j in range(i + 1, n + 1):
            substring = s[i:j]
            if is_palindrome(substring):
                palindromes.append(substring)

    return palindromes

# Example usage
input_string = "abracecar"
palindromic_substrings = find_palindromic_substrings(input_string)
print("Palindromic substrings:", palindromic_substrings)

 run_command